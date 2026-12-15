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
"""验证离线转换的时间对齐、原始 JPEG、并行确定性与发布保护。"""

import fcntl
import io
import json
import sys
from fractions import Fraction
from pathlib import Path
from threading import Event
from typing import Any

import cv2
import numpy as np
import pytest

pytest.importorskip("datasets")
pytest.importorskip("av")

import av
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from scripts import convert_umi_record_to_lerobot as converter, segment_umi_record as segmenter

pytestmark = pytest.mark.dataset


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    """构造一份带有 raw 子目录的推理会话，兼测直接读取原始目录的入口。"""
    root = tmp_path / "session/raw"
    (root / "meta").mkdir(parents=True)
    info = {
        "format": "handumi_ros2_raw_v1",
        "repo_id": "local/test",
        "task": "pick and place",
        "fps": 30,
        "robot_type": "rm75b",
        "names": [f"joint{i}.pos" for i in range(1, 8)] + ["right_gripper.normalized"],
        "command_semantics": "published_or_null_during_return",
        "resolution": [96, 64],
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    return root


def _record(
    raw: Path,
    index: int = 0,
    *,
    openings: tuple[float, ...] = (0.8, 0.7, 0.6, 0.8, 1.0),
    published: int = 3,
    legacy: bool = False,
    corrupt_last: bool = False,
) -> list[bytes]:
    """按录制器的包格式直接封装 JPEG，第二帧模拟复用上一张图像。"""
    path = raw / f"episodes/{index:06d}"
    path.mkdir(parents=True)
    rows = []
    frames: list[bytes] = []
    for i, opening in enumerate(openings):
        offset = index * 10 + i
        if i == 1:
            frames.append(frames[0])
        else:
            bgr: np.ndarray = np.full((64, 96, 3), [offset, 80, 200], dtype=np.uint8)
            frames.append(cv2.imencode(".jpg", bgr)[1].tobytes())
        row = {
            "frame_index": i,
            "stamp_ns": i + 1,
            "image_stamp_ns": 1 if i == 1 else i + 1,
            "state": [float(offset)] * 7 + [opening],
            "command": [float(offset + 100)] * 7 + [0.0] if i < published else None,
        }
        if not legacy:
            row.update(
                command_source="published" if i < published else "return",
                actual_tcp=None if i == 1 else [float(i), 0, 0, 0, 0, 0, 1],
                target_tcp=[i + 0.5, 0, 0, 0, 0, 0, 2 if i == 1 else 1] if i < published else None,
            )
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows), path / "samples.parquet")
    if corrupt_last:
        frames[-1] = frames[-1][:-2]
    with (
        av.open(io.BytesIO(frames[0]), format="mjpeg", options={"framerate": "30"}) as template,
        av.open(str(path / "right_wrist.avi"), "w", format="avi") as video,
    ):
        stream = video.add_stream_from_template(template.streams.video[0], opaque=True)
        stream.time_base = Fraction(1, 30)
        for i, payload in enumerate(frames):
            packet = av.Packet(payload)
            packet.stream = stream
            packet.time_base = Fraction(1, 30)
            packet.pts = packet.dts = i
            packet.duration = 1
            packet.is_keyframe = True
            video.mux(packet)
    return frames


@pytest.mark.parametrize(("mode", "length"), [("future_state", 4), ("command", 2)])
def test_alignment_and_jpeg(raw: Path, tmp_path: Path, mode: str, length: int) -> None:
    """两种标签都取下一帧夹爪实测值，TCP、图像和关节观测始终同拍。"""
    frames = _record(raw)
    output = tmp_path / "converted"
    converter.convert(raw, output, action_source=mode)
    dataset = LeRobotDataset("local/test", root=output, video_backend="pyav")
    assert (dataset.num_episodes, len(dataset), dataset.fps) == (1, length, 30)
    table = pq.read_table(output / "data")
    assert [image["bytes"] for image in table[converter.IMAGE_KEY].to_pylist()] == frames[:length]
    assert not (output / "videos").exists()
    stats = json.loads((output / "meta/stats.json").read_text())[converter.IMAGE_KEY]
    assert stats["count"] == [length]
    rgb = np.stack([cv2.imdecode(np.frombuffer(f, np.uint8), 1)[:, :, ::-1] for f in frames[:length]])
    np.testing.assert_allclose(np.ravel(stats["mean"]), rgb.mean(axis=(0, 1, 2)) / 255)
    for i in range(length):
        item = dataset[i]
        np.testing.assert_allclose(item["observation.state"][:7], i)
        np.testing.assert_allclose(item["action"][:7], i + 1 + (100 if mode == "command" else 0))
        assert float(item["action"][7]) == pytest.approx([0.7, 0.6, 0.8, 1.0][i])
        assert float(item["timestamp"]) == pytest.approx(i / 30)
        np.testing.assert_array_equal(item["observation.tcp_valid"], [i != 1, i in (0, 2)])
        np.testing.assert_allclose(
            item["observation.actual_tcp"], [i, 0, 0, 0, 0, 0, 1] if i != 1 else np.zeros(7)
        )
        np.testing.assert_allclose(
            item["observation.target_tcp"], [i + 0.5, 0, 0, 0, 0, 0, 1] if i in (0, 2) else np.zeros(7)
        )
        np.testing.assert_allclose(item[converter.IMAGE_KEY], rgb[i].transpose(2, 0, 1) / 255, atol=1e-7)


def test_out_of_order_and_legacy(raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """强制第二个保留回合先完成，检查串并行输出一致及原始编号映射。"""
    _record(raw)
    _record(raw, 1, openings=(1.0, 0.5, 0.2))
    _record(raw, 2, published=1)
    _record(raw, 3, published=5, legacy=True)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    converter.convert(raw, serial, workers=1, action_source="command")
    finished = Event()
    write = converter._write_episode

    def reordered(ep: converter.Episode, *args: Any) -> converter.Stats:
        """用事件保证并行路径确实发生乱序写入。"""
        if ep.index == 0:
            assert finished.wait(10)
        result = write(ep, *args)
        if ep.index == 1:
            finished.set()
        return result

    monkeypatch.setattr(converter, "_write_episode", reordered)
    converter.convert(raw, parallel, workers=2, action_source="command")
    for file in serial.rglob("*"):
        if file.is_file():
            assert file.read_bytes() == (parallel / file.relative_to(serial)).read_bytes()
    summary = json.loads((parallel / "meta/handumi_convert.json").read_text())
    assert summary["source_episode_indices"] == [0, 3]
    assert summary["eval_split"] == 0.1
    assert summary["eval_split_strategy"] == "random"
    assert summary["eval_split_seed"] == 1000
    assert sorted(summary["train_episodes"] + summary["eval_episodes"]) == [0, 1]
    assert len(summary["eval_episodes"]) == 1
    assert summary["skipped_episodes"] == [
        {"source_episode_index": 1, "reason": "incomplete_gripper_cycle"},
        {"source_episode_index": 2, "reason": "insufficient_commands"},
    ]
    assert summary["arm_action"] == "command[t+1]"
    data = pq.read_table(parallel / "data")
    assert data["index"].to_pylist() == list(range(6))
    assert data["episode_index"].to_pylist() == [0, 0, 1, 1, 1, 1]
    assert data["observation.tcp_valid"].to_pylist()[2:] == [[0, 0]] * 4
    assert data["observation.actual_tcp"].to_pylist()[2:] == [[0.0] * 7] * 4


@pytest.mark.parametrize(
    "fault", ["jpeg", "stamp_ns", "image_stamp_ns", "frame_index", "command_source", "rows"]
)
def test_reject_invalid_input(raw: Path, tmp_path: Path, fault: str) -> None:
    """即使尾帧不参与训练也须校验，失败后不遗留半成品。"""
    _record(raw)
    _record(raw, 1, corrupt_last=fault == "jpeg")
    if fault != "jpeg":
        path = raw / "episodes/000001/samples.parquet"
        rows = pq.read_table(path).to_pylist()
        if fault == "rows":
            rows.pop()
        else:
            rows[-1][fault] = "published" if fault == "command_source" else 1
        pq.write_table(pa.Table.from_pylist(rows), path)
    output = tmp_path / "bad"
    with pytest.raises((RuntimeError, ValueError), match="000001"):
        converter.convert(raw, output, workers=2, action_source="command")
    assert not output.exists()
    assert not list(tmp_path.glob(".bad.convert-*"))


def test_cli_lock_and_output(raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """录制锁、已存在路径和源目录内的输出均受保护，推理会话按外层名称发布。"""
    _record(raw)
    output = tmp_path / "lerobot_session"
    with (raw.parent / ".raw.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            converter.convert(raw, output)
    with pytest.raises(ValueError, match="原始目录外"):
        converter.convert(raw, raw / "inner")
    with pytest.raises(ValueError, match="正整数"):
        converter.convert(raw, output, workers=0)
    monkeypatch.setattr(sys, "argv", ["convert", str(raw.parent)])
    converter.main()
    assert json.loads((output / "meta/handumi_convert.json").read_text())["action_source"] == "future_state"
    with pytest.raises(ValueError, match="尚不存在"):
        converter.convert(raw, output)


def test_training_stats(raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """跳过中间回合后，尾部验证回合的极值不得进入训练统计。"""
    _record(raw)
    _record(raw, 1, openings=(1.0, 0.5, 0.2))
    _record(raw, 2)
    output = tmp_path / "converted"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert",
            str(raw),
            "--output",
            str(output),
            "--eval-split",
            "0.5",
            "--eval-split-strategy",
            "tail",
            "--eval-split-seed",
            "42",
        ],
    )
    converter.main()
    report = json.loads((output / "meta/handumi_convert.json").read_text())
    assert report["source_episode_indices"] == [0, 2]
    assert report["train_episodes"] == [0] and report["eval_episodes"] == [1]
    assert report["eval_split"] == 0.5 and report["eval_split_seed"] == 42
    assert report["eval_split_strategy"] == "tail"
    stats = json.loads((output / "meta/stats.json").read_text())
    assert stats["observation.state"]["max"][0] == 3
    assert stats["action"]["max"][0] == 4
    assert stats["observation.state"]["count"] == stats["action"]["count"] == [4]
    assert stats[converter.IMAGE_KEY]["count"] == [8]


def test_single_episode_split(raw: Path, tmp_path: Path) -> None:
    """保留单回合转换能力，同时拒绝会清空训练集的显式划分。"""
    _record(raw)
    output = tmp_path / "converted"
    with pytest.raises(ValueError, match="0 training episodes"):
        converter.convert(raw, output, eval_split=0.1)
    converter.convert(raw, output)
    report = json.loads((output / "meta/handumi_convert.json").read_text())
    assert report["eval_split"] == 0 and report["eval_episodes"] == []
    assert report["train_episodes"] == [0]


def test_all_skipped(raw: Path, tmp_path: Path) -> None:
    """只有闭合没有重新张开时不发布空数据集。"""
    _record(raw, openings=(1.0, 0.7, 0.1))
    with pytest.raises(ValueError, match="没有可用回合"):
        converter.convert(raw, tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


# 前三帧确认张开，第 3～7 帧开度稳定，第 5 帧为持物峰值。
OPENINGS = (1.0, 1.0, 0.8, 0.4003, 0.4005, 0.4002, 0.4001, 0.4, 0.8, 1.0, 1.0, 1.0)
HEIGHTS = (320, 31, 30, 60, 100, 180, 170, 40, 45, 110, 220, 400)


def _trajectory(
    raw: Path,
    index: int = 0,
    *,
    heights: tuple[int | None, ...] = HEIGHTS,
    openings: tuple[float, ...] = OPENINGS,
    published: int = 11,
) -> list[bytes]:
    """模拟闭合、抬升、放置及撤离，最后一帧默认是自动回位。"""
    frames = _record(raw, index, openings=openings, published=published)
    path = raw / f"episodes/{index:06d}/samples.parquet"
    rows = pq.read_table(path).to_pylist()
    for row, height in zip(rows, heights, strict=True):
        row["actual_tcp"] = None if height is None else [0, 0, height / 1000, 0, 0, 0, 1]
    pq.write_table(pa.Table.from_pylist(rows), path)
    return frames


@pytest.mark.parametrize("mode", ["command", "future_state"])
def test_split_alignment(raw: Path, tmp_path: Path, mode: str) -> None:
    """峰值交接不重复样本，两个阶段均不能拿回位段作为动作标签。"""
    frames = _trajectory(raw)
    _record(raw, 1, openings=(1.0, 0.5, 0.4))
    _trajectory(raw, 2)
    segments = tmp_path / "segments.json"
    segmenter.segment(raw.parent, segments)
    doc = json.loads(segments.read_text())
    first, skipped, _ = doc["episodes"]
    assert [
        first[k] for k in ("close_frame", "split_frame", "auto_split_frame", "open_frame", "end_frame")
    ] == [3, 5, 5, 8, 10]
    assert skipped["status"] == "rejected"
    assert skipped["reason"] == "incomplete_gripper_cycle"
    assert len(list((tmp_path / "segments_plots").glob("*.png"))) == 3
    for stage, start, end in (("pick", 0, 5), ("place", 5, 10)):
        out = tmp_path / stage
        converter.convert(raw, out, action_source=mode, stage=stage, segments=segments, workers=2)
        dataset = LeRobotDataset("local/test", root=out, video_backend="pyav")
        assert dataset.num_episodes == 2
        assert dataset[0]["task"] == stage
        assert len(dataset) == 2 * (end - start)
        meta = json.loads((out / "meta/handumi_convert.json").read_text())
        assert meta["source_episode_indices"] == [0, 2]
        assert meta["source_frame_ranges"] == [{"start_frame": start, "end_frame": end}] * 2
        assert meta["stage"] == stage
        table = pq.read_table(out / "data")
        assert table["index"].to_pylist() == list(range(len(dataset)))
        assert table["frame_index"].to_pylist() == list(range(end - start)) * 2
        assert [img["bytes"] for img in table[converter.IMAGE_KEY].to_pylist()[: end - start]] == frames[
            start:end
        ]
        for local, original in enumerate(range(start, end)):
            item = dataset[local]
            assert float(item["timestamp"]) == pytest.approx(local / 30)
            assert float(item["observation.state"][0]) == original
            assert float(item["observation.actual_tcp"][2]) == pytest.approx(HEIGHTS[original] / 1000)
            assert float(item["observation.target_tcp"][0]) == (0 if original == 1 else original + 0.5)
            assert float(item["action"][0]) == original + 1 + (100 if mode == "command" else 0)
            assert float(item["action"][-1]) == pytest.approx(OPENINGS[original + 1])
        stats = json.loads((out / "meta/stats.json").read_text())
        assert stats["action"]["count"] == [end - start]
        assert stats[converter.IMAGE_KEY]["count"] == [len(dataset)]
        serial = tmp_path / f"{stage}-serial"
        converter.convert(raw, serial, action_source=mode, stage=stage, segments=segments, workers=1)
        for file in serial.rglob("*"):
            if file.is_file():
                assert file.read_bytes() == (out / file.relative_to(serial)).read_bytes()


def test_local_grip_and_debounce(raw: Path, tmp_path: Path) -> None:
    """模拟阈值抖动、峰值处短暂越界和下降时再次夹紧，三个事件均不应推迟切分。"""
    openings = (
        1.0,
        1.0,
        1.0,
        0.79,
        0.79,
        0.81,
        0.65,
        0.4731,
        0.473,
        0.473,
        0.473,
        0.473,
        0.81,
        0.81,
        0.455,
        0.455,
        0.455,
        0.455,
        0.455,
        0.8,
        0.9,
        1.0,
    )
    heights = (
        320,
        270,
        200,
        140,
        100,
        50,
        20,
        10,
        12,
        25,
        70,
        130,
        180,
        160,
        120,
        90,
        60,
        40,
        30,
        40,
        60,
        120,
    )
    _trajectory(raw, openings=openings, heights=heights, published=len(openings))
    path = tmp_path / "segments.json"
    segmenter.segment(raw, path)
    doc = json.loads(path.read_text())
    entry = doc["episodes"][0]
    assert doc["thresholds"]["debounce_frames"] == 3
    assert entry["status"] == "accepted"
    assert (entry["close_frame"], entry["split_frame"], entry["open_frame"]) == (7, 12, 19)
    # 转换、重绘也须按防抖后的持物区间校验，即使分割帧瞬时越过开度阈值。
    segmenter.segment(raw, path, redraw=True)
    converter.convert(raw, tmp_path / "place", stage="place", segments=path)
    assert pq.read_table(tmp_path / "place/data")["observation.state"][0].as_py()[0] == 12
    del doc["thresholds"]["debounce_frames"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="持物阶段"):
        segmenter.segment(raw, path, redraw=True)
    entry["split_frame"] = 11
    path.write_text(json.dumps(doc))
    segmenter.segment(raw, path, redraw=True)


def test_short_or_unstable_grip(raw: Path, tmp_path: Path) -> None:
    """短暂闭合、未确认松爪和缺少稳定窗口的回合不能自动接受。"""
    _record(raw, openings=(1.0,) * 3 + (0.4,) * 2 + (1.0,) * 3, published=8)
    _record(raw, 1, openings=(1.0,) * 3 + (0.4,) * 5 + (1.0,) * 2, published=10)
    _trajectory(raw, 2, openings=(*OPENINGS[:3], 0.55, 0.53, 0.51, 0.49, 0.47, *OPENINGS[8:]))
    _trajectory(raw, 3, openings=(*OPENINGS[:4], 0.41, *OPENINGS[5:]))
    path = tmp_path / "segments.json"
    segmenter.segment(raw, path)
    assert [e["reason"] for e in json.loads(path.read_text())["episodes"]] == [
        "incomplete_gripper_cycle",
        "incomplete_gripper_cycle",
        "unstable_grip",
        "unstable_grip",
    ]
    # 完整任务保留最初的逐帧判定，短周期仍允许转换。
    converter.convert(raw, tmp_path / "full")
    assert json.loads((tmp_path / "full/meta/info.json").read_text())["total_episodes"] == 4


def test_review_and_manual_correction(raw: Path, tmp_path: Path) -> None:
    """运动异常时等待人工确认，重绘不能改动 JSON，人工可提前结束撤离。"""
    _trajectory(raw, heights=(*HEIGHTS[:5], None, *HEIGHTS[6:]))
    _trajectory(raw, 1, heights=tuple(30 for _ in HEIGHTS))
    _trajectory(raw, 2, heights=(*HEIGHTS[:8], 179, 210, 230, 250))
    _trajectory(raw, 3, heights=(*HEIGHTS[:9], 46, 47, 400))
    _record(raw, 4, openings=(1.0,) * 3 + ((0.4,) * 5 + (1.0,) * 3) * 2, published=19)
    _trajectory(raw, 5, published=8)
    _record(raw, 6, openings=OPENINGS, published=12, legacy=True)
    _trajectory(raw, 7)
    segments = tmp_path / "segments.json"
    segmenter.segment(raw, segments)
    doc = json.loads(segments.read_text())
    entries = doc["episodes"]
    assert [e["reason"] for e in entries[:-1]] == [
        "invalid_actual_tcp",
        "insufficient_lift",
        "insufficient_descent",
        "insufficient_retreat",
        "multiple_gripper_cycles",
        "no_published_retreat",
        "invalid_actual_tcp",
    ]
    assert all(e["status"] == "review" for e in entries[:-1])
    entries[-1]["status"] = "rejected"
    segments.write_text(json.dumps(doc))
    out = tmp_path / "place"
    with pytest.raises(ValueError, match="没有可用回合"):
        converter.convert(raw, out, stage="place", segments=segments)
    entries[0].update(status="manual", split_frame=4, end_frame=9)
    segments.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="已存在"):
        segmenter.segment(raw, segments)
    segmenter.segment(raw, segments, redraw=True)
    assert segments.read_text() == json.dumps(doc)
    converter.convert(raw, out, stage="place", segments=segments)
    table = pq.read_table(out / "data")
    assert len(table) == 5
    assert table["observation.state"][0].as_py()[0] == 4
    assert table["action"][-1].as_py()[0] == 9


@pytest.mark.parametrize(
    "fault", ["duplicate", "missing", "source", "fingerprint", "split", "end", "open", "cycle", "status"]
)
def test_invalid_segments(raw: Path, tmp_path: Path, fault: str) -> None:
    """标注错配、非法帧号和绕过完整开合检查均应阻止发布。"""
    _trajectory(raw)
    _record(raw, 1, openings=(1.0, 0.5, 0.4))
    path = tmp_path / "segments.json"
    segmenter.segment(raw, path)
    doc = json.loads(path.read_text())
    first, second = doc["episodes"]
    if fault == "duplicate":
        second["source_episode_index"] = 0
    elif fault == "missing":
        doc["episodes"].pop()
    elif fault == "source":
        doc["repo_id"] = "local/other"
    elif fault == "fingerprint":
        first["samples_sha256"] = "wrong"
    elif fault == "split":
        first["split_frame"] = 0
    elif fault == "end":
        first["end_frame"] = 11
    elif fault == "open":
        first["split_frame"] = 8
    elif fault == "cycle":
        second.update(status="manual", split_frame=1, end_frame=2)
    else:
        first["status"] = "typo"
    path.write_text(json.dumps(doc))
    out = tmp_path / "bad"
    with pytest.raises(ValueError):
        converter.convert(raw, out, stage="pick", segments=path)
    assert not out.exists()


def test_segment_cli(raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """测试自定义阈值、阶段参数互斥和手动裁剪撤离段的下界。"""
    _trajectory(raw)
    path = tmp_path / "custom.json"
    monkeypatch.setattr(sys, "argv", ["segment", str(raw), "--output", str(path), "--lift-mm", "200"])
    segmenter.main()
    assert json.loads(path.read_text())["episodes"][0]["reason"] == "insufficient_lift"
    with pytest.raises(ValueError, match="--segments"):
        converter.convert(raw, tmp_path / "full", segments=path)
    with pytest.raises(ValueError, match="--segments"):
        converter.convert(raw, tmp_path / "pick", stage="pick")
    doc = json.loads(path.read_text())
    doc["episodes"][0].update(status="manual", end_frame=8)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="晚于松爪帧"):
        converter.convert(raw, tmp_path / "place", stage="place", segments=path)
    with pytest.raises(ValueError, match="容差"):
        segmenter.Thresholds(tolerance=-1)
    with pytest.raises(ValueError, match="防抖"):
        segmenter.Thresholds(debounce_frames=0)
    with pytest.raises(ValueError, match="高度"):
        segmenter.Thresholds(retreat_mm=float("nan"))
