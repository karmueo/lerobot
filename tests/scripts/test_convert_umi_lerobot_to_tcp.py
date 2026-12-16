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
"""验证 RM75B 关节数据到 TCP 训练集的回合边界、动作语义和训练配置。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("datasets")
pytest.importorskip("av")

import pyarrow.parquet as pq

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset_image_transforms
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from scripts import (
    convert_umi_lerobot_to_tcp as tcp,
    convert_umi_record_to_lerobot as raw,
    launch_handumi_training as launcher,
)

pytestmark = pytest.mark.dataset


def _recording(tmp_path: Path, fault: str = "") -> Path:
    """两个回合共享分片，第二个回合的平移范围明显超出训练回合。"""
    root = tmp_path / "source"
    dataset = LeRobotDataset.create(
        repo_id="local/source",
        root=root,
        fps=30,
        features=raw._features(32, 24),
        robot_type="rm75b",
        use_videos=False,
        video_backend="pyav",
    )
    for episode, step in enumerate((0.1, 1.0)):
        length = 1 if fault == "short" and episode else 4
        for i in range(length):
            # 起点绕 z 旋转 90 度，基座系正 y 移动应映射到起始系正 x。
            theta = np.pi / 2 + 0.2 * i
            quat = np.array([0, 0, np.sin(theta / 2), np.cos(theta / 2)]) * (-1) ** i
            bad = episode == 1 and i == 3
            if bad and fault == "quaternion":
                quat.fill(0)
            state = np.array([i] * 7 + [i / 3], dtype=np.float32)
            action = np.array([i + 1] * 7 + [min((i + 1) / 3, 1.0)], dtype=np.float32)
            # 首帧没有前序动作，越界测试只触发夹爪范围检查。
            if episode and i == 0 and fault in ("below", "above"):
                state[-1] = -0.01 if fault == "below" else 1.01
            if episode and i == 1 and fault == "alignment":
                action[0] = 0
            dataset.add_frame(
                {
                    tcp.STATE: state,
                    tcp.ACTION: action,
                    tcp.TCP: np.array([episode + 1, 2 + i * step, 3, *quat], dtype=np.float32),
                    "observation.target_tcp": np.zeros(7, dtype=np.float32),
                    tcp.VALID: np.array([int(not (bad and fault == "invalid")), 0], dtype=np.int64),
                    tcp.IMAGE: np.full((24, 32, 3), episode * 40 + i, dtype=np.uint8),
                    "task": "pick",
                }
            )
        dataset.save_episode()
    dataset.finalize()
    (root / "meta/handumi_convert.json").write_text(json.dumps({"action_source": "future_state"}))
    return root


def test_workers_match_serial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一分片的回合并行转换后，数据、回合顺序和统计量应与单线程一致。"""
    source = _recording(tmp_path)
    serial = tcp.convert(source, tmp_path / "serial", workers=1)
    monkeypatch.setattr(sys, "argv", ["convert", str(source), "--workers", "2"])
    tcp.main()
    parallel = tmp_path / "source_tcp"
    for directory in ("data", "meta/episodes"):
        assert pq.read_table(serial / directory).equals(pq.read_table(parallel / directory))
    for filename in ("meta/stats.json", "meta/handumi_tcp.json"):
        assert json.loads((serial / filename).read_text()) == json.loads((parallel / filename).read_text())


@pytest.mark.parametrize("workers", [0, -1])
def test_invalid_workers(tmp_path: Path, workers: int) -> None:
    """非法并行度应在读取源数据前被拒绝。"""
    with pytest.raises(ValueError, match="--workers 必须为正整数"):
        tcp.convert(tmp_path, workers=workers)


@pytest.mark.parametrize("merged", [True, False])
def test_convert_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, merged: bool) -> None:
    """首帧归零、夹爪独立，最后一个动作来自本回合末行。"""
    source = _recording(tmp_path)
    if merged:
        (source / "meta/handumi_convert.json").rename(source / "meta/handumi_merge.json")
    monkeypatch.setattr(sys, "argv", ["convert", str(source), "--eval-split-strategy", "tail"])
    tcp.main()
    output = tmp_path / "source_tcp"
    ds = LeRobotDataset("handumi/source_tcp", root=output, video_backend="pyav")
    assert (ds.num_frames, ds.num_episodes) == (6, 2)
    assert ds[0][tcp.IMAGE].shape == (3, 24, 32)
    assert ds[3]["task"] == "pick"
    table = pq.read_table(output / "data")
    assert table["index"].to_pylist() == list(range(6))
    assert table["frame_index"].to_pylist() == [0, 1, 2] * 2
    assert table["episode_index"].to_pylist() == [0] * 3 + [1] * 3
    original = pq.read_table(source / "data")
    assert table[tcp.IMAGE].to_pylist() == [original[tcp.IMAGE][i].as_py() for i in (0, 1, 2, 4, 5, 6)]
    for episode, step in enumerate((0.1, 1.0)):
        expected = np.array([[step * i, 0, 0, 0, 0, 0.2 * i, i / 3] for i in range(4)])
        rows = table.slice(episode * 3, 3)
        np.testing.assert_allclose(rows[tcp.STATE].to_pylist(), expected[:-1], atol=1e-6)
        np.testing.assert_allclose(rows[tcp.ACTION].to_pylist(), expected[1:], atol=1e-6)
    stats = ds.meta.stats
    assert stats[tcp.STATE]["max"][0] == pytest.approx(0.2)
    assert stats[tcp.ACTION]["max"][0] == pytest.approx(0.3)
    assert stats[tcp.ACTION]["count"].item() == 3
    assert stats[tcp.IMAGE]["count"].item() == 6
    report = json.loads((output / "meta/handumi_tcp.json").read_text())
    assert report["train_episodes"] == [0] and report["eval_episodes"] == [1]
    assert report["dropped_frames"] == 2
    metadata = json.loads((output / "meta/fastumi.json").read_text())
    assert metadata["pose_frame"] == "episode_start_tcp"
    assert metadata["action_time_reference"] == "actual_tcp[t+1]"
    assert metadata["action_layout"] == "xyz_rotvec_gripper"
    with pytest.raises(ValueError, match="尚不存在"):
        tcp.convert(source, output)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("quaternion", "回合 1：帧 3：TCP 四元数"),
        ("invalid", "回合 1：帧 3：实测 TCP"),
        ("below", "回合 1：帧 0：夹爪开度超出"),
        ("above", "回合 1：帧 0：夹爪开度超出"),
        ("short", "至少需要两帧"),
        ("alignment", "回合 1：帧 1：动作"),
        ("source", "future_state"),
        ("shape", "维度不匹配"),
    ],
)
def test_reject_invalid_recordings(tmp_path: Path, fault: str, error: str) -> None:
    """第二回合出错时也不得发布已经转换的第一回合。"""
    source = _recording(tmp_path, fault)
    if fault == "source":
        (source / "meta/handumi_convert.json").write_text(json.dumps({"action_source": "command"}))
    if fault == "shape":
        path = source / "meta/info.json"
        info = json.loads(path.read_text())
        info["features"][tcp.STATE]["shape"] = [7]
        path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=error):
        tcp.convert(source)
    assert list(tmp_path.iterdir()) == [source]


def test_interrupted_conversion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """写分片中断时清理临时目录，不触碰输入。"""
    source = _recording(tmp_path)

    def interrupt(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(tcp, "write_table_one_row_group_per_episode", interrupt)
    with pytest.raises(KeyboardInterrupt):
        tcp.convert(source)
    assert list(tmp_path.iterdir()) == [source]


def test_training_and_finetuning_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """通过训练入口相同的解析器验证双卡启动、检查点继承和真实两帧观测。"""
    root = Path(__file__).resolve().parents[2] / "scripts/config/umi"
    monkeypatch.setattr(launcher, "check_gpu_availability", lambda ids, env: None)
    monkeypatch.setattr(parser, "_config_path_args", {})
    monkeypatch.setattr(parser, "_config_yaml_overrides", {})
    # 仅模拟配置检查，不分配 CUDA 张量。
    monkeypatch.setattr("lerobot.configs.policies.is_torch_device_available", lambda device: True)

    @parser.wrap()
    def parse(cfg: TrainPipelineConfig) -> TrainPipelineConfig:
        cfg.validate()
        return cfg

    model = tmp_path / "pretrained_model_ema"
    for name, lr in (("train", 1e-4), ("finetune", 1e-5)):
        path = root / f"dp_rm75b_tcp_{name}.yaml"
        if name == "finetune":
            config = yaml.safe_load(path.read_text())
            config["policy"]["path"] = str(model)
            path = tmp_path / "finetune.yaml"
            path.write_text(yaml.safe_dump(config))
        command, env = launcher.prepare_launch(path, "lerobot-train", "test", {})
        assert "--nproc-per-node=2" in command and env["CUDA_VISIBLE_DEVICES"] == "0,1"
        monkeypatch.setattr(sys, "argv", command[-3:])
        cfg = parse()
        assert isinstance(cfg.policy, DiffusionConfig)
        assert not cfg.resume and cfg.eval_use_ema
        assert cfg.optimizer.lr == pytest.approx(lr)
        assert not cfg.policy.use_relative_pose
        assert cfg.policy.observation_delta_indices == [-1, 0]
        assert cfg.policy.action_delta_indices == list(range(-1, 15))
        assert cfg.policy.n_action_steps == 8
        transform = make_dataset_image_transforms(cfg, training=False)
        frames = torch.stack([torch.full((3, 18, 32), v, dtype=torch.uint8) for v in (0, 255)])
        images = transform(frames)
        # 新训和继承检查点的微调都保留 16:9 画幅，白色帧边缘不应出现黑边。
        assert cfg.policy.resize_mode == "letterbox"
        assert images.shape == (2, 3, 180, 320)
        torch.testing.assert_close(images[0], torch.zeros_like(images[0]))
        torch.testing.assert_close(images[1], torch.ones_like(images[1]))
        if name == "train":
            assert cfg.batch_size == 256
            assert cfg.accelerator.mixed_precision == "bf16"
            assert cfg.dataset.image_cache.enable
            cfg.policy.save_pretrained(model)
        else:
            assert cfg.policy.pretrained_path == model
            assert cfg.batch_size == 128
            assert cfg.accelerator.mixed_precision == "no"
            assert not cfg.dataset.image_cache.enable
