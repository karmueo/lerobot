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
"""HandUMI 原始采样的读取、校验和分段标注匹配。"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .import_utils import _datasets_available

if TYPE_CHECKING or _datasets_available:
    import pyarrow as pa
    import pyarrow.parquet as pq


FPS = 30
GRIPPER_THRESHOLD = 0.8
JOINT_NAMES = [f"joint{i}.pos" for i in range(1, 8)] + ["right_gripper.normalized"]


def publish_dataset(stage: Path, output: Path) -> None:
    """在 Linux 上原子发布数据集，拒绝覆盖并发任务创建的同名目录。"""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    at_fdcwd, no_replace = -100, 1
    if rename(at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(output), no_replace) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(output))


@contextmanager
def locked_record(source: Path) -> Iterator[Path]:
    """兼容推理会话的 raw 子目录，与录制端共用锁，防止分析途中追加回合。"""
    source = source.expanduser().resolve(strict=True)
    if not (source / "meta/info.json").is_file() and (source / "raw/meta/info.json").is_file():
        source = (source / "raw").resolve()
    lock_path = source.with_name(f".{source.name}.lock")
    with os.fdopen(os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield source


def read_info(source: Path) -> dict[str, Any]:
    """仅接受记录端的新旧两种指令语义，防止混入其他格式的 HandUMI 数据。"""
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    if (
        info["format"] != "handumi_ros2_raw_v1"
        or info["robot_type"] != "rm75b"
        or info["fps"] != FPS
        or info["names"] != JOINT_NAMES
        or info["command_semantics"]
        not in ("same_sample_published_command", "published_or_null_during_return")
        or not info["repo_id"].strip()
        or not info["task"].strip()
        or len(info["resolution"]) != 2
        or any(type(n) is not int or n <= 0 for n in info["resolution"])
    ):
        raise ValueError("原始录制格式、机器人配置或分辨率不匹配")
    return info


def _vectors(column: pa.ChunkedArray, width: int) -> np.ndarray:
    """拒绝非数值、空元素以及长度异常的向量，保留双精度用于四元数检查。"""
    values = np.asarray(column.to_pylist())
    if (
        values.shape != (len(column), width)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"样本须由 {width} 个有限数值组成")
    return values.astype(np.float64, copy=False)


def joints(column: pa.ChunkedArray) -> np.ndarray:
    """以记录端使用的 float32 精度校验七轴关节和归一化夹爪开度。"""
    values: np.ndarray = _vectors(column, 8).astype(np.float32)
    if not np.isfinite(values).all() or np.any((values[:, 7] < 0) | (values[:, 7] > 1)):
        raise ValueError("关节值非有限或夹爪开度超出 [0, 1]")
    return values


def _published_count(table: pa.Table) -> int:
    """回位只能是连续的空指令后缀；旧版没有来源列，必须全部存在指令。"""
    missing = table["command"].is_null().to_numpy()
    if "command_source" not in table.column_names:
        if missing.any():
            raise ValueError("未标记来源的指令不能为空")
        return len(table)
    count = len(table) - int(missing.sum())
    expected = np.arange(len(table)) >= count
    if not np.array_equal(missing, expected) or not np.array_equal(
        table["command_source"].to_numpy(), np.where(expected, "return", "published")
    ):
        raise ValueError("command_source 与指令或回位顺序不符")
    return count


def tcp_poses(table: pa.Table, key: str) -> tuple[np.ndarray, np.ndarray]:
    """缺失、旧版缺列和非单位四元数均填零，另用有效位区分。"""
    poses: np.ndarray = np.zeros((len(table), 7), dtype=np.float64)
    valid: np.ndarray = np.zeros(len(table), dtype=bool)
    if key in table.column_names:
        column = table[key]
        positions = np.flatnonzero(column.is_valid().to_numpy())
        if len(positions):
            values = _vectors(column.drop_null(), 7)
            unit = np.abs(np.linalg.norm(values[:, 3:], axis=1) - 1) <= 1e-7
            poses[positions[unit]] = values[unit]
            valid[positions[unit]] = True
    return poses, valid


def _check_timestamps(table: pa.Table) -> None:
    """按完整回合验证时间戳，允许片段首帧复用上一帧的图像。"""
    stamps = table["stamp_ns"].to_numpy()
    previous = np.concatenate(([0], stamps[:-1]))
    images = table["image_stamp_ns"].to_numpy()
    valid = (
        (table["frame_index"].to_numpy() == np.arange(len(table)))
        & (stamps > previous)
        & (images > 0)
        & ((images == stamps) | (images == previous))
    )
    if not valid.all():
        raise ValueError(f"第 {np.flatnonzero(~valid)[0]} 帧时间戳或序号异常")


@dataclass(frozen=True)
class RawEpisode:
    """保留原始序号与全段采样，published 为去掉自动回位后的有效帧数。"""

    path: Path
    table: pa.Table
    states: np.ndarray
    published: int

    @property
    def index(self) -> int:
        """原始回合号不随过滤和切片改变。"""
        return int(self.path.name)

    @property
    def fingerprint(self) -> str:
        """同一 repo_id 可以被多次录制，按小型采样表内容匹配标注。"""
        return hashlib.sha256((self.path / "samples.parquet").read_bytes()).hexdigest()

    def cycles(self, stop: int | None = None, *, debounce_frames: int = 1) -> list[tuple[int, int]]:
        """返回完整开合的闭合区间。默认逐帧判定，保留完整任务的原始过滤规则。"""
        opened = self.states[:stop, -1] >= np.float32(GRIPPER_THRESHOLD)
        edges = np.flatnonzero(opened[1:] != opened[:-1]) + 1
        bounds = np.r_[0, edges, len(opened)]
        # 只看持续足够久的状态段，短暂越过阈值不打断持物。帧号回溯到该段首帧。
        confirmed = bounds[:-1][np.diff(bounds) >= debounce_frames]
        cycles = []
        seen_open = False
        start = None
        for frame in confirmed:
            if opened[frame]:
                seen_open = True
                if start is not None:
                    cycles.append((start, int(frame)))
                    start = None
            elif seen_open and start is None:
                start = int(frame)
        return cycles


def read_episodes(source: Path) -> Iterator[RawEpisode]:
    """按原始目录顺序读取，不解码视频。"""
    for index, path in enumerate(sorted((source / "episodes").iterdir())):
        if path.name != f"{index:06d}" or path.is_symlink() or not path.is_dir():
            raise ValueError(f"原始回合目录编号异常：{path}")
        try:
            table = pq.read_table(path / "samples.parquet", use_threads=False)
            if len(table) < 2:
                raise ValueError("原始回合至少需要两帧")
            _check_timestamps(table)
            yield RawEpisode(path, table, joints(table["state"]), _published_count(table))
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"{path.name} 采样错误：{exc}") from exc


@dataclass(frozen=True)
class SegmentAnnotations:
    """重绘和转换需沿用标注生成时的防抖规则。"""

    entries: list[dict[str, Any]]
    debounce_frames: int


def load_segments(path: Path, repo_id: str) -> SegmentAnnotations:
    """要求标注覆盖所有回合，防止错序、重复或遗漏导致静默丢失数据。"""
    doc = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if (
        not isinstance(doc, dict)
        or doc.get("schema_version") != 1
        or doc.get("repo_id") != repo_id
        or doc.get("fps") != FPS
        or not isinstance(doc.get("episodes"), list)
    ):
        raise ValueError("标注格式、数据集或帧率不匹配")
    entries: list[dict[str, Any]] = doc["episodes"]
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or entry.get("source_episode_index") != index:
            raise ValueError(f"标注回合编号异常：期望 {index:06d}")
    # 旧标注没有防抖字段，继续按单帧开合校验。
    thresholds = doc.get("thresholds", {})
    if not isinstance(thresholds, dict):
        raise ValueError("标注阈值格式异常")
    debounce = thresholds.get("debounce_frames", 1)
    if type(debounce) is not int or debounce < 1:
        raise ValueError("标注防抖帧数须为正整数")
    return SegmentAnnotations(entries, debounce)


def checked_segment(raw: RawEpisode, annotations: SegmentAnnotations) -> dict[str, Any]:
    """人工复核可覆盖运动趋势判定，但不能跨越回位、跳过开合或产生空片段。"""
    entries = annotations.entries
    if raw.index >= len(entries):
        raise ValueError(f"{raw.path.name} 缺少标注")
    entry = entries[raw.index]
    if entry.get("total_frames") != len(raw.table) or entry.get("samples_sha256") != raw.fingerprint:
        raise ValueError(f"{raw.path.name} 标注与原始采样不匹配")
    status = entry.get("status")
    if status in ("review", "rejected"):
        return entry
    if status not in ("accepted", "manual"):
        raise ValueError(f"{raw.path.name} 标注状态异常")
    split, end = entry.get("split_frame"), entry.get("end_frame")
    if type(split) is not int or type(end) is not int or not 0 < split < end < raw.published:
        raise ValueError(f"{raw.path.name} 分段帧范围异常")
    # 结束帧只提供动作标签，至少要给松爪后的撤离留出一步。
    # 在原始操作段确认松爪，人工裁剪尾帧不能改变此前的状态切换时刻。
    cycles = raw.cycles(raw.published, debounce_frames=annotations.debounce_frames)
    if not any(start <= split < opened < end for start, opened in cycles):
        raise ValueError(f"{raw.path.name} 分割点须在持物阶段，结束帧须晚于松爪帧")
    return entry
