# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""用临时采集验证 UMI 数据合并、训练统计及输出保护。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("datasets")
pytest.importorskip("av")

import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.io_utils import write_table_one_row_group_per_episode
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from scripts import convert_umi_record_to_lerobot as converter, merge_umi_lerobot as merger

pytestmark = pytest.mark.dataset


@pytest.fixture
def recordings(tmp_path: Path) -> Path:
    """反序创建两个目录，每个目录有两个不同长度的回合，共享数据分片。"""
    source = tmp_path / "records"
    (source / "notes").mkdir(parents=True)
    for name, offset in (("b", 40), ("a", 0)):
        root = source / name
        dataset = LeRobotDataset.create(
            repo_id=f"local/{name}",
            root=root,
            fps=30,
            features=converter._features(32, 24),
            robot_type="rm75b",
            use_videos=False,
            video_backend="pyav",
        )
        for episode, length in enumerate((3, 5)):
            for i in range(length):
                value = offset + 10 * episode + i
                state = np.array([value / 100] * 7 + [0.5], dtype=np.float32)
                dataset.add_frame(
                    {
                        "observation.state": state,
                        "action": state + np.float32(0.01),
                        "observation.actual_tcp": np.full(7, value, dtype=np.float32),
                        "observation.target_tcp": np.full(7, value + 1, dtype=np.float32),
                        "observation.tcp_valid": np.array([1, i % 2], dtype=np.int64),
                        converter.IMAGE_KEY: np.full((24, 32, 3), value, dtype=np.uint8),
                        "task": "pick" if name == "a" else "place",
                    }
                )
            dataset.save_episode()
        dataset.finalize()
        (root / "meta/handumi_convert.json").write_text(json.dumps({"action_source": "future_state"}))
    return source


def test_cli_and_training_stats(recordings: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """按任务留出各自的末回合，关节统计只含两个训练回合。"""
    monkeypatch.setattr(sys, "argv", ["merge", str(recordings), "--eval-split-strategy", "tail"])
    merger.main()
    output = recordings.with_name("merged_records")
    report = json.loads((output / "meta/handumi_merge.json").read_text())
    assert report["train_episodes"] == [0, 2]
    assert report["eval_episodes"] == [1, 3]
    assert [s["episode_range"] for s in report["sources"]] == [[0, 2], [2, 4]]
    assert [s["path"] for s in report["sources"]] == ["a", "b"]
    original = pa.concat_tables([pq.read_table(recordings / name / "data") for name in ("a", "b")])
    merged = pq.read_table(output / "data")
    for key in set(original.column_names) - {"index", "episode_index", "task_index"}:
        assert original[key].equals(merged[key]), key
    assert merged["index"].to_pylist() == list(range(16))
    assert merged["episode_index"].to_pylist() == [0] * 3 + [1] * 5 + [2] * 3 + [3] * 5
    assert merged["task_index"].to_pylist() == [0] * 8 + [1] * 8

    # 源文件移走后仍能独立解码图像，跨来源的第一个观测必须在本回合补帧。
    recordings.rename(recordings.with_name("moved"))
    dataset = LeRobotDataset(
        "local/merged",
        root=output,
        video_backend="pyav",
        delta_timestamps={"observation.state": [-1 / 30, 0], "action": [0, 1 / 30]},
    )
    assert dataset[8]["task"] == "place"
    assert dataset[8][converter.IMAGE_KEY].shape == (3, 24, 32)
    assert dataset[8]["observation.state_is_pad"].tolist() == [True, False]
    assert dataset[7]["action_is_pad"].tolist() == [False, True]
    for key in merger.JOINT_KEYS:
        train = np.array(original[key].to_pylist())[[0, 1, 2, 8, 9, 10]]
        stats = dataset.meta.stats[key]
        assert stats["count"].tolist() == [6]
        for stat in ("min", "max", "mean", "std"):
            np.testing.assert_allclose(stats[stat], getattr(train, stat)(axis=0), atol=1e-7)
    assert dataset.meta.stats[converter.IMAGE_KEY]["count"].tolist() == [16]
    assert dataset.meta.stats["index"]["max"].tolist() == [15]


def test_repeated_task(recordings: Path, tmp_path: Path) -> None:
    """同名任务只登记一次，关闭验证划分时统计全部回合。"""
    output = merger.merge(recordings, tmp_path / "merged", eval_split=0)
    # 将合并结果作为一份新来源，验证相同任务的映射能复用。
    output.rename(recordings / "c")
    merged = merger.merge(recordings, tmp_path / "again", eval_split=0)
    dataset = LeRobotDataset("local/again", root=merged, video_backend="pyav")
    assert dataset.meta.total_tasks == 2
    assert dataset.meta.stats["action"]["count"].tolist() == [32]
    assert dataset[16]["task"] == "pick"
    assert dataset[24]["task"] == "place"


@pytest.mark.parametrize("fault", ["features", "source", "missing", "index"])
def test_reject_inconsistent_data(recordings: Path, tmp_path: Path, fault: str) -> None:
    """检查预检失败和中途读取失败均不会留下可被误用的部分输出。"""
    root = recordings / "b"
    if fault == "features":
        path = root / "meta/info.json"
        info = json.loads(path.read_text())
        del info["features"]["observation.tcp_valid"]
        path.write_text(json.dumps(info))
    elif fault == "source":
        (root / "meta/handumi_convert.json").write_text(json.dumps({"action_source": "command"}))
    elif fault == "missing":
        (root / "data").rename(root / "missing")
    else:
        path = next((root / "data").rglob("*.parquet"))
        table = pq.read_table(path)
        table = table.set_column(table.schema.get_field_index("index"), "index", pa.array([1] * len(table)))
        write_table_one_row_group_per_episode(table, path)
    with pytest.raises((ValueError, FileNotFoundError)):
        merger.merge(recordings, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob(".out.merge-*"))


def test_duplicate_source(recordings: Path, tmp_path: Path) -> None:
    """软链接别名不得让同一回合同时进入训练和验证。"""
    (recordings / "alias").symlink_to(recordings / "a", target_is_directory=True)
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="重复数据集"):
        merger.merge(recordings, output)
    assert not output.exists()


def test_protect_existing_output(tmp_path: Path) -> None:
    """拒绝无数据目录、已有路径及输入目录下的输出。"""
    source = tmp_path / "empty"
    source.mkdir()
    with pytest.raises(ValueError, match="至少需要两份"):
        merger.merge(source)
    for output in (source / "nested", tmp_path):
        with pytest.raises(ValueError, match="尚不存在"):
            merger.merge(source, output)
