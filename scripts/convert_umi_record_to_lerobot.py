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
r"""将 HandUMI 的原始 MJPEG 和关节记录并行转换为 LeRobot v3，无需 ROS 2。

示例：
    uv run --extra dataset python scripts/convert_umi_record_to_lerobot.py \
        data/handumi_data/raw/umi_teleop_record_20261215113200 \
        --output data/handumi_data/lerobot_umi_teleop_record_20261215113200
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from tqdm import tqdm

from lerobot.utils.import_utils import _av_available, _datasets_available, require_package
from lerobot.utils.umi_record import (
    FPS,
    GRIPPER_THRESHOLD,
    JOINT_NAMES,
    SegmentAnnotations,
    checked_segment,
    joints,
    load_segments,
    locked_record,
    publish_dataset,
    read_episodes,
    read_info,
    tcp_poses,
)

if TYPE_CHECKING or _av_available:
    import av
if TYPE_CHECKING or (_datasets_available and _av_available):
    import pyarrow as pa

    from lerobot.datasets.compute_stats import (
        aggregate_stats,
        auto_downsample_height_width,
        compute_episode_stats,
        get_feature_stats,
        sample_indices,
    )
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import split_episodes_by_task
    from lerobot.datasets.feature_utils import get_hf_features_from_features
    from lerobot.datasets.io_utils import write_stats, write_table_one_row_group_per_episode

TCP_FIELDS = ("actual_tcp", "target_tcp")
IMAGE_KEY = "observation.images.right_wrist"
ACTION_SOURCES = ("future_state", "command")
STAGES = ("full", "pick", "place")
Stats = dict[str, dict[str, np.ndarray]]


@dataclass(frozen=True)
class Episode:
    """筛选时确定目标回合号与全局起点，使分片写入顺序不影响训练索引。"""

    path: Path
    index: int
    start: int
    length: int
    samples: pa.Table
    states: np.ndarray
    offset: int = 0  # 片段首帧在原始回合中的位置，start 则是输出数据集的全局起点。


def _features(width: int, height: int) -> dict[str, dict]:
    """沿用记录端的关节顺序、基座系 TCP 坐标和原始 RGB 分辨率。"""
    vector = {"dtype": "float32", "shape": (8,), "names": JOINT_NAMES}
    tcp = {"dtype": "float32", "shape": (7,), "names": ["x", "y", "z", "qx", "qy", "qz", "qw"]}
    return {
        "observation.state": dict(vector),
        "action": dict(vector),
        **{f"observation.{key}": dict(tcp) for key in TCP_FIELDS},
        "observation.tcp_valid": {"dtype": "int64", "shape": (2,), "names": list(TCP_FIELDS)},
        IMAGE_KEY: {"dtype": "image", "shape": (height, width, 3), "names": ["height", "width", "channels"]},
    }


def _select_episodes(
    source: Path,
    size: tuple[int, int],
    action_source: str,
    stage: str,
    annotations: SegmentAnnotations | None,
) -> tuple[list[Episode], list[dict]]:
    """在完整回合上检查开合，只对通过校验的回合选取训练片段。"""
    episodes: list[Episode] = []
    skipped: list[dict] = []
    start = 0
    for raw in read_episodes(source):
        path, table = raw.path, raw.table
        with av.open(str(path / "right_wrist.avi")) as video:
            if video.format.name != "avi" or len(video.streams.video) != 1:
                raise ValueError(f"{path.name} 要求单路 MJPEG AVI")
            stream = video.streams.video[0]
            if (
                stream.frames != len(table)
                or stream.codec_context.name != "mjpeg"
                or (stream.width, stream.height) != size
                or stream.average_rate != FPS
            ):
                raise ValueError(f"{path.name} 视频与采样表不匹配")
        offset = 0
        end = (raw.published if action_source == "command" else len(table)) - 1
        reason = None
        if annotations is not None:
            entry = checked_segment(raw, annotations)
            if entry["status"] in ("rejected", "review"):
                reason = entry.get("reason") or entry["status"]
            elif stage == "pick":
                end = entry["split_frame"]
            else:
                offset, end = entry["split_frame"], entry["end_frame"]
        elif not raw.cycles():
            reason = "incomplete_gripper_cycle"
        elif end < 1:
            reason = "insufficient_commands"
        if reason:
            skipped.append({"source_episode_index": raw.index, "reason": reason})
            print(f"跳过回合 {path.name}（{reason}）", file=sys.stderr)
            continue
        length = end - offset
        episodes.append(Episode(path, len(episodes), start, length, table, raw.states, offset))
        start += length
    if annotations is not None and len(annotations.entries) != len(episodes) + len(skipped):
        raise ValueError("标注与原始回合数不匹配")
    if not episodes:
        raise ValueError("没有可用回合，请检查夹爪开合、指令数量和分段标注")
    return episodes, skipped


def _numeric_data(ep: Episode, action_source: str) -> dict[str, np.ndarray]:
    """共享交接帧只作为 pick 的末动作来源和 place 的首观测。"""
    n = ep.length
    table = ep.samples.slice(ep.offset, n + 1)
    states = ep.states[ep.offset : ep.offset + n + 1]
    actions = states[1:]
    if action_source == "command":
        actions = joints(table["command"].slice(1, n))
        actions[:, -1] = states[1:, -1]
    frames: np.ndarray = np.arange(n, dtype=np.int64)
    tcp_valid: np.ndarray = np.zeros((n, 2), dtype=np.int64)
    data = {
        "observation.state": states[:n],
        "action": actions,
        "observation.tcp_valid": tcp_valid,
        "frame_index": frames,
        "timestamp": frames / FPS,
        "episode_index": np.full(n, ep.index, dtype=np.int64),
        "index": frames + ep.start,
        "task_index": np.zeros(n, dtype=np.int64),
    }
    for i, key in enumerate(TCP_FIELDS):
        poses, valid = tcp_poses(table.slice(0, n), key)
        tcp_valid[:, i] = valid
        data[f"observation.{key}"] = poses.astype(np.float32)
    return data


def _read_images(
    ep: Episode, size: tuple[int, int], stopped: Event
) -> tuple[pa.ChunkedArray, dict[str, np.ndarray]]:
    """逐包校验全部图像，直接封装 JPEG；只保留统计抽样帧的降采样副本。"""
    width, height = size
    selected = set(sample_indices(ep.length))
    samples = []
    chunks = []
    pending = []
    count = 0
    with av.open(str(ep.path / "right_wrist.avi")) as video:
        for packet in video.demux(video=0):
            if not packet.size:
                continue
            if stopped.is_set():
                raise RuntimeError("转换已取消")
            index = count
            count += 1
            jpeg = bytes(packet)
            if not jpeg.startswith(b"\xff\xd8") or b"\xff\xd9" not in jpeg:
                raise ValueError(f"第 {index} 帧 JPEG 不完整")
            bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (height, width, 3):
                raise ValueError(f"第 {index} 帧 JPEG 解码失败或尺寸不符")
            # 全段仍校验 JPEG，片段内的统计抽样和图片名使用局部序号。
            index -= ep.offset
            if not 0 <= index < ep.length:
                continue
            if index in selected:
                # 先切片再复制，避免保留原始 1080p 像素或为整帧做颜色转换。
                samples.append(auto_downsample_height_width(bgr.transpose(2, 0, 1))[::-1].copy())
            pending.append({"bytes": jpeg, "path": f"{index:06d}.jpg"})
            # 分批构建 Arrow 数组，避免同时保存整回合的 Python 字节串和 Arrow 副本。
            if len(pending) == 64 or index + 1 == ep.length:
                chunks.append(
                    pa.array(pending, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
                )
                pending.clear()
    if count != len(ep.samples):
        raise ValueError(f"实际 JPEG 数 {count} 与采样行数 {len(ep.samples)} 不符")

    stats = get_feature_stats(np.stack(samples), axis=(0, 2, 3), keepdims=True)
    # LeRobot 使用回合总长度作为聚合权重，RGB 统计量归一化到 [0, 1]。
    stats = {key: values if key == "count" else values[0] / 255 for key, values in stats.items()}
    stats["count"] = np.array([ep.length])
    return pa.chunked_array(chunks), stats


def _write_episode(
    ep: Episode,
    path: Path,
    size: tuple[int, int],
    action_source: str,
    features: dict,
    schema: pa.Schema,
    stopped: Event,
) -> Stats:
    """一个工作线程独占一个分片，按 Hugging Face schema 写入单个回合行组。"""
    data = _numeric_data(ep, action_source)
    images, image_stats = _read_images(ep, size, stopped)
    stats = compute_episode_stats({**data}, features)
    stats[IMAGE_KEY] = image_stats
    columns: dict[str, Any] = {IMAGE_KEY: images}
    for key, values in data.items():
        if values.ndim == 2:
            columns[key] = pa.FixedSizeListArray.from_arrays(values.ravel(), values.shape[1])
        else:
            columns[key] = values
    table = pa.Table.from_pydict(columns, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table_one_row_group_per_episode(table, path)
    return {key: stats[key] for key in features}


def _write_dataset(
    meta: LeRobotDatasetMetadata,
    episodes: list[Episode],
    task: str,
    size: tuple[int, int],
    action_source: str,
    workers: int,
) -> dict[int, Stats]:
    """按实际写入的帧数更新进度，主线程仅按录制顺序合并小型统计和回合元数据。"""
    meta.save_episode_tasks([task])
    schema = get_hf_features_from_features(meta.features).arrow_schema
    total = sum(ep.length for ep in episodes)
    stopped = Event()
    results: dict[int, Stats] = {}
    with (
        tqdm(total=total, unit="帧", desc=f"并行转换（{workers} 线程）", dynamic_ncols=True) as progress,
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="umi") as pool,
    ):
        pending = {}
        try:
            for ep in episodes:
                chunk, file = divmod(ep.index, meta.chunks_size)
                path = meta.root / meta.data_path.format(chunk_index=chunk, file_index=file)
                future = pool.submit(
                    _write_episode, ep, path, size, action_source, meta.features, schema, stopped
                )
                pending[future] = ep
            for future in as_completed(pending):
                ep = pending[future]
                try:
                    results[ep.index] = future.result()
                except Exception as exc:
                    raise RuntimeError(f"回合 {ep.path.name} 转换失败：{exc}") from exc
                progress.update(ep.length)
        finally:
            stopped.set()
            for future in pending:
                future.cancel()
        progress.set_description_str("汇总元数据")
        for ep in episodes:
            chunk, file = divmod(ep.index, meta.chunks_size)
            meta.save_episode(
                ep.index,
                ep.length,
                [task],
                results[ep.index],
                {
                    "data/chunk_index": chunk,
                    "data/file_index": file,
                    "dataset_from_index": ep.start,
                    "dataset_to_index": ep.start + ep.length,
                },
            )
        if meta.total_frames != total or meta.total_episodes != len(episodes):
            raise ValueError("转换后的回合数或帧数不一致")
        progress.set_description_str("转换完成")
    return results


def convert(
    source: Path,
    output: Path,
    *,
    workers: int | None = None,
    action_source: str = "future_state",
    stage: str = "full",
    segments: Path | None = None,
    eval_split: float | None = None,
    eval_split_strategy: Literal["random", "tail"] = "random",
    eval_split_seed: int = 1000,
) -> None:
    """锁定已封口的原始记录，全量校验并在全部分片成功后发布数据集。"""
    require_package("av", extra="dataset")
    require_package("datasets", extra="dataset")
    if action_source not in ACTION_SOURCES:
        raise ValueError(f"不支持的动作来源：{action_source}")
    if workers is not None and workers < 1:
        raise ValueError("--workers 必须为正整数")
    if stage not in STAGES or (stage == "full") != (segments is None):
        raise ValueError("pick/place 必须指定 --segments，full 不使用分段标注")
    output = output.expanduser().absolute()
    with locked_record(source) as source:
        if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
            raise ValueError("请指定原始目录外尚不存在的输出目录")
        info = read_info(source)
        width, height = info["resolution"]
        size = (width, height)
        annotations = load_segments(segments, info["repo_id"]) if segments is not None else None
        episodes, skipped = _select_episodes(source, size, action_source, stage, annotations)
        task = info["task"] if stage == "full" else stage
        # 按过滤后的连续编号划分。单回合默认全部保留，显式要求留出时仍严格校验。
        if eval_split is None:
            eval_split = 0.1 if len(episodes) > 1 else 0.0
        train, evaluation = split_episodes_by_task(
            range(len(episodes)), [[task]] * len(episodes), eval_split, eval_split_strategy, eval_split_seed
        )
        if workers is None:
            workers = min(32, len(os.sched_getaffinity(0)))
        workers = min(workers, len(episodes))
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{output.name}.convert-", dir=output.parent) as work:
            staging = Path(work) / "dataset"
            meta = LeRobotDatasetMetadata.create(
                repo_id=info["repo_id"],
                root=staging,
                fps=FPS,
                features=_features(width, height),
                robot_type=info["robot_type"],
                use_videos=False,
            )
            try:
                results = _write_dataset(meta, episodes, task, size, action_source, workers)
            finally:
                meta.finalize()
            # 保留全量回合元数据和图像统计，仅用训练回合计算 ACT 的状态和动作归一化参数。
            training = [{key: results[i][key] for key in ("observation.state", "action")} for i in train]
            meta.stats.update(aggregate_stats(training))
            write_stats(meta.stats, staging)
            summary = {
                "eval_split": eval_split,
                "eval_split_strategy": eval_split_strategy,
                "eval_split_seed": eval_split_seed,
                "train_episodes": train,
                "eval_episodes": evaluation,
                "schema_version": 2,
                "action_source": action_source,
                "arm_action": "command[t+1]" if action_source == "command" else "feedback[t+1]",
                "gripper_action": "feedback[t+1]",
                "gripper_cycle_threshold": GRIPPER_THRESHOLD,
                "total_raw_episodes": len(episodes) + len(skipped),
                "source_episode_indices": [int(ep.path.name) for ep in episodes],
                "skipped_episodes": skipped,
            }
            if annotations is not None:
                summary["stage"] = stage
                summary["source_frame_ranges"] = [
                    {"start_frame": ep.offset, "end_frame": ep.offset + ep.length} for ep in episodes
                ]
            (staging / "meta/handumi_convert.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            publish_dataset(staging, output)
            print(f"已保存 {meta.total_episodes} 个回合、{meta.total_frames} 帧到 {output}")


def main() -> None:
    """解析与 umi_record convert 兼容的命令行参数。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="原始录制目录或包含 raw/ 的推理会话")
    parser.add_argument("--output", type=Path, help="默认新建 lerobot_<输入目录名>，分段时追加阶段名")
    parser.add_argument("--stage", choices=STAGES, default="full", help="完整任务、抓取或放置")
    parser.add_argument("--segments", type=Path, help="分段转换时使用 segment_umi_record.py 生成的 JSON")
    parser.add_argument("--workers", type=int, help="并行回合数，默认按可用 CPU 数选择，最多 32")
    parser.add_argument(
        "--action-source",
        choices=ACTION_SOURCES,
        default="future_state",
        help="下一拍七轴动作来源，默认实测状态，夹爪始终使用下一拍实测开度",
    )
    parser.add_argument("--eval-split", type=float, help="验证回合比例，默认 0.1，仅保留一回合时默认 0")
    parser.add_argument(
        "--eval-split-strategy", choices=("random", "tail"), default="random", help="划分方式"
    )
    parser.add_argument("--eval-split-seed", type=int, default=1000, help="随机划分种子")
    args = parser.parse_args()
    source = args.source.expanduser()
    if source.name in ("", ".."):
        source = source.resolve()
    suffix = "" if args.stage == "full" else f"_{args.stage}"
    output = args.output or source.with_name(f"lerobot_{source.name}{suffix}")
    cv2.setNumThreads(1)
    started = perf_counter()
    try:
        convert(
            source,
            output,
            workers=args.workers,
            action_source=args.action_source,
            stage=args.stage,
            segments=args.segments,
            eval_split=args.eval_split,
            eval_split_strategy=args.eval_split_strategy,
            eval_split_seed=args.eval_split_seed,
        )
    except BlockingIOError:
        parser.error("原始目录正在使用，请先停止录制或等待其他转换完成")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        parser.error(f"转换失败：{exc}")
    print(f"转换耗时 {perf_counter() - started:.2f} 秒")


if __name__ == "__main__":
    main()
