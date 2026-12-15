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
r"""按夹爪开度和基座系 TCP 高度标注 HandUMI 原始回合。

    uv run --extra dataset python scripts/segment_umi_record.py RAW --output segments.json

查看 segments_plots/ 后，将需修正的回合改为 manual 并填写 split_frame、end_frame
（从零开始，含结束帧），或改为 rejected 排除。追加 --redraw 只重绘，不写回 JSON。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lerobot.utils.import_utils import require_package
from lerobot.utils.umi_record import (
    FPS,
    GRIPPER_THRESHOLD,
    RawEpisode,
    checked_segment,
    load_segments,
    locked_record,
    read_episodes,
    read_info,
    tcp_poses,
)


@dataclass(frozen=True)
class Thresholds:
    """夹爪开度按 [0, 1] 归一化，三个高度变化量均以毫米为单位。"""

    tolerance: float = 0.001
    stable_frames: int = 5
    lift_mm: float = 10.0
    descent_mm: float = 10.0
    retreat_mm: float = 10.0
    debounce_frames: int = 3

    def __post_init__(self) -> None:
        """拒绝无法形成有效判定窗口的阈值。"""
        if not 0 <= self.tolerance <= 1 or self.stable_frames < 1:
            raise ValueError("开度容差须在 [0, 1] 内，稳定帧数须为正整数")
        if self.debounce_frames < 1:
            raise ValueError("防抖帧数须为正整数")
        if any(not np.isfinite(v) or v <= 0 for v in (self.lift_mm, self.descent_mm, self.retreat_mm)):
            raise ValueError("高度变化阈值必须是有限正数")


def detect(raw: RawEpisode, z: np.ndarray, limits: Thresholds) -> dict[str, Any]:
    """只在持物区间找峰值。z 为实测高度（毫米），无效位置为 NaN。"""
    result: dict[str, Any] = {
        "source_episode_index": raw.index,
        "total_frames": len(raw.table),
        "samples_sha256": raw.fingerprint,
        "status": "review",
        "close_frame": None,
        "auto_split_frame": None,
        "split_frame": None,
        "open_frame": None,
        "end_frame": raw.published - 1,
        "reason": None,
    }
    cycles = raw.cycles(debounce_frames=limits.debounce_frames)
    if not cycles:
        return {**result, "status": "rejected", "reason": "incomplete_gripper_cycle"}
    if len(cycles) > 1:
        return {**result, "reason": "multiple_gripper_cycles"}
    start, opened = cycles[0]
    result["open_frame"] = opened
    if opened + max(2, limits.debounce_frames) > raw.published:
        return {**result, "reason": "no_published_retreat"}

    # 只看首次稳定窗口内的极差，搬运时再次夹紧不应推迟闭合帧。
    gripper = raw.states[start:opened, -1]
    if len(gripper) < limits.stable_frames:
        return {**result, "reason": "unstable_grip"}
    windows = np.lib.stride_tricks.sliding_window_view(gripper, limits.stable_frames)
    upper = windows.max(axis=1)
    matches = np.flatnonzero((upper < GRIPPER_THRESHOLD) & (upper - windows.min(axis=1) <= limits.tolerance))
    if not len(matches):
        return {**result, "reason": "unstable_grip"}
    close = start + int(matches[0])
    result["close_frame"] = close
    if not np.isfinite(z[close : raw.published]).all():
        return {**result, "reason": "invalid_actual_tcp"}

    # 初始位姿和撤离高度可能高于持物峰值，禁止越过松爪帧搜索。
    split = close + int(np.argmax(z[close:opened]))
    result.update(auto_split_frame=split, split_frame=split)
    if z[split] - z[close] < limits.lift_mm:
        result["reason"] = "insufficient_lift"
    elif z[split] - z[opened] < limits.descent_mm:
        result["reason"] = "insufficient_descent"
    elif z[opened : raw.published].max() - z[opened] < limits.retreat_mm:
        result["reason"] = "insufficient_retreat"
    else:
        result["status"] = "accepted"
    return result


def draw_plot(path: Path, gripper: np.ndarray, z: np.ndarray, entry: dict[str, Any]) -> None:
    """共用帧轴绘制两条曲线，缺失 TCP 留空，灰色尾段不参与训练。"""
    canvas: np.ndarray = np.full((710, 1280, 3), 255, dtype=np.uint8)
    ink = (66, 49, 33)
    green, blue, orange = (92, 130, 14), (190, 85, 16), (24, 94, 204)
    left, right = 90, 1230
    last = len(gripper) - 1

    def x(frame: int) -> int:
        return left + round(frame * (right - left) / last)

    def label(value: str, px: int, py: int, color: tuple[int, int, int] = ink, scale: float = 0.55) -> None:
        cv2.putText(canvas, value, (px, py), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    status = entry["status"]
    label(f"Episode {entry['source_episode_index']:06d}   /   {status.upper()}", left, 38, ink, 0.8)
    if entry.get("reason"):
        label(str(entry["reason"]), 590, 38, orange)
    split, end = entry.get("split_frame"), entry.get("end_frame")
    markers = [
        ("Close", entry.get("close_frame"), blue),
        ("Split", split, orange),
        ("Open", entry.get("open_frame"), green),
        ("End", end, ink),
    ]
    for i, (name, frame, color) in enumerate(markers):
        label(f"{name}  {frame if frame is not None else '-'}", left + 225 * i, 77, color)
    if split is not None:
        label("PICK", 1030, 77, blue)
        label("PLACE", 1120, 77, green)

    finite = z[np.isfinite(z)]
    low = float(np.floor(finite.min() / 10) * 10) if finite.size else 0
    high = max(low + 10, float(np.ceil(finite.max() / 10) * 10)) if finite.size else 100
    for values, title, top, minimum, maximum in (
        (gripper, "Gripper opening", 130, 0.0, 1.0),
        (z, "Base TCP Z (mm)", 415, low, high),
    ):
        bottom = top + 220
        label(title, left, top - 14)
        if end is not None and 0 <= end <= last:
            canvas[top:bottom, x(end) : right] = (240, 240, 240)
            if split is not None and 0 < split < end:
                canvas[top:bottom, left : x(split)] = (255, 245, 232)
                canvas[top:bottom, x(split) : x(end)] = (238, 249, 232)
        for j in range(6):
            py = bottom - 44 * j
            cv2.line(canvas, (left, py), (right, py), (217, 217, 217))
            label(f"{minimum + (maximum - minimum) * j / 5:.1f}", 16, py + 5, ink, 0.46)
        if values is gripper:
            py = bottom - round(220 * GRIPPER_THRESHOLD)
            for px in range(left, right, 14):
                cv2.line(canvas, (px, py), (px + 6, py), green)
            label(f"Open >= {GRIPPER_THRESHOLD}", 810, top - 14)
            close = entry.get("close_frame")
            if close is not None:
                label(f"At close {gripper[close]:.5f}", 1000, top - 14, blue)
        elif not finite.size:
            label("No valid actual_tcp", left + 25, top + 100, orange)
        for _, frame, color in markers:
            if frame is not None and 0 <= frame <= last:
                cv2.line(canvas, (x(frame), top), (x(frame), bottom), color, 2)
        previous = None
        for frame, value in enumerate(values):
            if not np.isfinite(value):
                previous = None
                continue
            point = (x(frame), bottom - round(220 * (float(value) - minimum) / (maximum - minimum)))
            if previous is not None:
                cv2.line(canvas, previous, point, ink, 2, cv2.LINE_AA)
            previous = point
    for frame in np.linspace(0, last, min(last + 1, 11), dtype=int):
        label(str(frame), x(int(frame)) - 10, 662)
    label("Raw frame", 600, 693)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"曲线图写入失败：{path}")


def segment(source: Path, output: Path, *, limits: Thresholds = Thresholds(), redraw: bool = False) -> None:
    """首次运行生成独立标注；重绘时仅校验并读取已有人工修改。"""
    require_package("datasets", extra="dataset")
    output = output.expanduser().absolute()
    plots = output.with_name(f"{output.stem}_plots")
    with locked_record(source) as source:
        if output.resolve().is_relative_to(source) or plots.resolve().is_relative_to(source):
            raise ValueError("请在原始目录外保存标注和曲线图")
        if not redraw and (output.exists() or plots.exists()):
            raise ValueError("标注或图表目录已存在，请换用新路径或指定 --redraw 重绘")
        info = read_info(source)
        existing = load_segments(output, info["repo_id"]) if redraw else None
        entries = []
        curves = []
        for raw in read_episodes(source):
            poses, valid = tcp_poses(raw.table, "actual_tcp")
            z = np.where(valid, poses[:, 2] * 1000, np.nan)
            entry = checked_segment(raw, existing) if existing is not None else detect(raw, z, limits)
            entries.append(entry)
            curves.append((raw.states[:, -1].copy(), z))
        if not entries or (existing is not None and len(existing.entries) != len(entries)):
            raise ValueError("没有原始回合或标注回合数不匹配")
        counts = Counter(entry["status"] for entry in entries)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not redraw:
            doc = {
                "schema_version": 1,
                "repo_id": info["repo_id"],
                "fps": FPS,
                "thresholds": {"open": GRIPPER_THRESHOLD, **asdict(limits)},
                "initial_counts": dict(counts),
                "episodes": entries,
            }
            with output.open("x", encoding="utf-8") as file:
                json.dump(doc, file, indent=2)
                file.write("\n")
        plots.mkdir(exist_ok=redraw)
        for index, (gripper, z) in enumerate(curves):
            draw_plot(plots / f"{index:06d}.png", gripper, z, entries[index])
        print(f"共 {len(entries)} 个回合，{dict(counts)}")
        print(f"标注：{output}\n曲线图：{plots}")


def main() -> None:
    """提供检测阈值和已有标注的只读重绘入口。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="原始录制目录或包含 raw/ 的推理会话")
    parser.add_argument("--output", type=Path, required=True, help="标注 JSON 路径")
    parser.add_argument("--redraw", action="store_true", help="根据已有 JSON 重绘，保留人工修改")
    parser.add_argument(
        "--tolerance",
        "--stable-tolerance",
        type=float,
        default=Thresholds.tolerance,
        help="稳定窗口内允许的最大开度极差（默认 0.001）",
    )
    parser.add_argument(
        "--stable-frames", type=int, default=Thresholds.stable_frames, help="闭合稳定窗口帧数（默认 5）"
    )
    parser.add_argument(
        "--debounce-frames",
        type=int,
        default=Thresholds.debounce_frames,
        help="确认开合状态的连续帧数（默认 3）",
    )
    parser.add_argument(
        "--lift-mm", type=float, default=Thresholds.lift_mm, help="最小抬升高度（默认 10 mm）"
    )
    parser.add_argument(
        "--descent-mm", type=float, default=Thresholds.descent_mm, help="最小下降高度（默认 10 mm）"
    )
    parser.add_argument(
        "--retreat-mm", type=float, default=Thresholds.retreat_mm, help="最小撤离高度（默认 10 mm）"
    )
    args = parser.parse_args()
    try:
        limits = Thresholds(
            tolerance=args.tolerance,
            stable_frames=args.stable_frames,
            lift_mm=args.lift_mm,
            descent_mm=args.descent_mm,
            retreat_mm=args.retreat_mm,
            debounce_frames=args.debounce_frames,
        )
        segment(args.source, args.output, limits=limits, redraw=args.redraw)
    except BlockingIOError:
        parser.error("原始目录正在使用，请先停止录制或等待其他转换完成")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(f"标注失败：{exc}")


if __name__ == "__main__":
    main()
