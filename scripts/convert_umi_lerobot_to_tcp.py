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
"""把 RM75B 的单份或合并 LeRobot 关节数据转换为回合首帧 TCP 坐标下的下一帧动作。"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
import torch
from tqdm import tqdm

from lerobot.processor.relative_pose_processor import quaternion_to_axis_angle, to_relative_pose
from lerobot.utils.import_utils import _av_available, _datasets_available, require_package
from lerobot.utils.umi_record import FPS, JOINT_NAMES, publish_dataset

if TYPE_CHECKING or (_datasets_available and _av_available):
    import pyarrow as pa
    import pyarrow.parquet as pq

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
    from lerobot.datasets.io_utils import (
        load_info,
        load_tasks,
        write_stats,
        write_table_one_row_group_per_episode,
    )

IMAGE = "observation.images.right_wrist"
TCP = "observation.actual_tcp"
VALID = "observation.tcp_valid"
STATE = "observation.state"
ACTION = "action"
DEFAULT_WORKERS = 32
Stats = dict[str, dict[str, np.ndarray]]
# 源分片路径、行组编号、预期行组总数和回合元数据。
EpisodeJob = tuple[Path, int, int, dict]


def _features(features: dict[str, dict]) -> dict[str, dict]:
    """确认输入各列的物理含义，输出仅保留腕部图像和策略所需的七维向量。"""
    for key, names in (
        (STATE, JOINT_NAMES),
        (ACTION, JOINT_NAMES),
        (TCP, ["x", "y", "z", "qx", "qy", "qz", "qw"]),
        (VALID, ["actual_tcp", "target_tcp"]),
    ):
        feature = features[key]
        if feature["names"] != names or feature["shape"] != (len(names),):
            raise ValueError(f"{key} 的字段顺序或维度不匹配")
    image = features[IMAGE]
    if image["dtype"] != "image" or len(image["shape"]) != 3 or image["shape"][-1] != 3:
        raise ValueError("需要内嵌的 RGB 腕部图像")
    vector = {
        "dtype": "float32",
        "shape": (7,),
        "names": ["x", "y", "z", "rx", "ry", "rz", "gripper"],
    }
    return {STATE: dict(vector), ACTION: dict(vector), IMAGE: image}


def _check(invalid: np.ndarray, message: str) -> None:
    """报告当前回合第一个异常帧，禁止跳过坏帧后把不相邻的状态拼成动作。"""
    indices = np.flatnonzero(invalid)
    if len(indices):
        raise ValueError(f"帧 {indices[0]}：{message}")


def _trajectory(table: pa.Table) -> np.ndarray:
    """以首帧为固定参考，末帧只提供最后一个动作的实测 TCP 和夹爪。"""
    # 同时核对分片中的实际列宽，避免过期的 info.json 让第七关节被误读为夹爪。
    for key, width in ((STATE, 8), (ACTION, 8), (TCP, 7), (VALID, 2)):
        column = table[key]
        _check(column.is_null().to_numpy(), f"{key} 不能为空")
        if not pa.types.is_fixed_size_list(column.type) or column.type.list_size != width:
            raise ValueError(f"{key} 应为 {width} 维定长向量")
    pose = np.stack(table[TCP].to_numpy()).astype(np.float64)
    state = np.stack(table[STATE].to_numpy())
    valid = np.stack(table[VALID].to_numpy())
    _check((valid[:, 0] != 1) | ~np.isfinite(pose).all(axis=1), "实测 TCP 无效")
    _check(~np.isfinite(state).all(axis=1), "关节或夹爪含非有限值")
    gripper = state[:, -1]
    _check((gripper < 0) | (gripper > 1), "夹爪开度超出 [0, 1]")
    actions = np.stack(table[ACTION].to_numpy())
    _check((actions[:-1] != state[1:]).any(axis=1), "动作与下一帧实测状态不符")
    norms = np.linalg.norm(pose[:, 3:], axis=1)
    _check(np.abs(norms - 1) > 1e-5, "TCP 四元数不是单位四元数")

    # 记录按 xyzw 排列，旋转工具按 wxyz 排列。统一符号以选择最短旋转。
    quat = torch.from_numpy(pose[:, [6, 3, 4, 5]] / norms[:, None])
    rotation = quaternion_to_axis_angle(torch.where(quat[:, :1] < 0, -quat, quat))
    values = torch.cat((torch.from_numpy(pose[:, :3]), rotation, torch.from_numpy(gripper[:, None])), dim=1)
    relative = to_relative_pose(values[None], values[:1], [0], [0])[0]
    relative[0, :6] = 0
    return relative.float().numpy()


def _image_stats(images: pa.ChunkedArray, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    """逐张校验保留帧，按框架采样计算 RGB 统计，写出时直接复用原始压缩字节。"""
    selected = set(sample_indices(len(images)))
    samples = []
    for i, image in enumerate(images):
        payload = image["bytes"].as_py()
        if not payload:
            raise ValueError(f"帧 {i}：缺少内嵌图像")
        bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != shape:
            raise ValueError(f"帧 {i}：图像解码失败或尺寸错误")
        if i in selected:
            samples.append(auto_downsample_height_width(bgr.transpose(2, 0, 1))[::-1].copy())
    stats = get_feature_stats(np.stack(samples), axis=(0, 2, 3), keepdims=True)
    result = {key: value[0] / 255 for key, value in stats.items() if key != "count"}
    result["count"] = np.array([len(images)])
    return result


def _write_episode(meta: LeRobotDatasetMetadata, row: dict, table: pa.Table, schema: pa.Schema) -> Stats:
    """校验原始回合边界，删去末行观测并重建全局索引和逐回合统计量。"""
    episode = row["episode_index"]
    # 每个先前回合恰好删除一行，输出起点无需依赖其他线程的完成顺序。
    start = row["dataset_from_index"] - episode
    if len(table) != row["length"]:
        raise ValueError("回合长度与行组不匹配")
    frames: np.ndarray = np.arange(len(table), dtype=np.int64)
    _check(table["episode_index"].to_numpy() != episode, "回合编号不匹配")
    _check(table["index"].to_numpy() != frames + start + episode, "全局索引不连续")
    _check(table["frame_index"].to_numpy() != frames, "回合帧号不连续")
    timestamps: np.ndarray = table["timestamp"].to_numpy()
    _check(~np.asarray(np.isclose(timestamps, frames / meta.fps, rtol=0, atol=1e-4)), "时间戳异常")
    tasks = table["task_index"].to_numpy()
    _check((tasks < 0) | (tasks >= len(meta.tasks)), "任务编号越界")
    if set(meta.tasks.index.take(np.unique(tasks[:-1]))) != set(row["tasks"]):
        raise ValueError("回合任务与保留帧不匹配")

    trajectory = _trajectory(table)
    n = len(table) - 1
    numeric = {
        STATE: trajectory[:-1],
        ACTION: trajectory[1:],
        "timestamp": timestamps[:n],
        "frame_index": frames[:n],
        "episode_index": table["episode_index"].to_numpy()[:n],
        "index": start + frames[:n],
        "task_index": tasks[:n],
    }
    stats = compute_episode_stats(numeric, meta.features)
    images = table[IMAGE].slice(0, n)
    stats[IMAGE] = _image_stats(images, meta.features[IMAGE]["shape"])
    columns: dict[str, Any] = {IMAGE: images}
    for key, values in numeric.items():
        columns[key] = pa.FixedSizeListArray.from_arrays(values.ravel(), 7) if values.ndim == 2 else values
    chunk, file = divmod(episode, meta.chunks_size)
    path = meta.root / meta.data_path.format(chunk_index=chunk, file_index=file)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table_one_row_group_per_episode(pa.Table.from_pydict(columns, schema=schema), path)
    return stats


def _plan_episode_jobs(source: Path, data_path: str, rows: list[dict]) -> list[EpisodeJob]:
    """按源分片定位行组，提交线程前校验所有回合，避免重复编号导致并发写入同一文件。"""

    def path_for(row: dict) -> Path:
        return source / data_path.format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )

    jobs: list[EpisodeJob] = []
    offset = 0
    for path, group in groupby(rows, path_for):
        group_rows = list(group)
        for i, row in enumerate(group_rows):
            episode = len(jobs)
            if (
                row["episode_index"] != episode
                or row["dataset_from_index"] != offset
                or row["dataset_to_index"] != offset + row["length"]
                or row["length"] < 2
            ):
                raise ValueError(f"{path} 回合 {episode}：回合索引或长度异常，至少需要两帧")
            jobs.append((path, i, len(group_rows), row))
            offset += row["length"]
    return jobs


def _write_data(
    source: Path,
    data_path: str,
    rows: list[dict],
    meta: LeRobotDatasetMetadata,
    train: set[int],
    workers: int,
) -> list[Stats]:
    """并行转换独立回合分片，主线程按源顺序提交元数据。"""
    schema = get_hf_features_from_features(meta.features).arrow_schema
    jobs = _plan_episode_jobs(source, data_path, rows)
    training: list[Stats] = []

    def write_one(job: EpisodeJob) -> Stats:
        """在线程内读取行组，只返回统计量，避免排队的任务占用图像内存。"""
        path, index, count, row = job
        try:
            with pq.ParquetFile(path) as parquet:
                if parquet.num_row_groups != count:
                    raise ValueError("需要每回合一个行组")
                table = parquet.read_row_group(index, use_threads=False)
            return _write_episode(meta, row, table, schema)
        except (ValueError, TypeError, IndexError, KeyError, cv2.error) as exc:
            raise ValueError(f"{path} 回合 {row['episode_index']}：{exc}") from exc

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="umi-tcp") as pool:
        results = pool.map(write_one, jobs)
        for episode, stats in enumerate(tqdm(results, total=len(rows), unit="回合", desc="转换 TCP")):
            row = rows[episode]
            n = row["length"] - 1
            start = meta.total_frames
            chunk, file = divmod(episode, meta.chunks_size)
            meta.save_episode(
                episode,
                n,
                row["tasks"],
                stats,
                {
                    "data/chunk_index": chunk,
                    "data/file_index": file,
                    "dataset_from_index": start,
                    "dataset_to_index": start + n,
                },
            )
            if episode in train:
                training.append({STATE: stats[STATE], ACTION: stats[ACTION]})
    return training


def convert(
    source: Path,
    output: Path | None = None,
    *,
    workers: int = DEFAULT_WORKERS,
    eval_split: float = 0.1,
    eval_split_strategy: Literal["random", "tail"] = "random",
    eval_split_seed: int = 1000,
) -> Path:
    """在独立临时目录构建训练集，全部验证通过后无覆盖发布。"""
    if workers < 1:
        raise ValueError("--workers 必须为正整数")
    require_package("datasets", extra="dataset")
    require_package("av", extra="dataset")
    source = source.expanduser().resolve(strict=True)
    output = output.expanduser().absolute() if output else source.with_name(f"{source.name}_tcp")
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("请指定源数据集外尚不存在的输出目录")
    info = load_info(source)
    if info.codebase_version != "v3.0" or info.robot_type != "rm75b" or info.fps != FPS:
        raise ValueError("仅支持 RM75B 的 LeRobot v3.0 30 FPS 数据")
    features = _features(info.features)
    reports = [source / "meta" / name for name in ("handumi_convert.json", "handumi_merge.json")]
    provenance = [json.loads(path.read_text(encoding="utf-8")) for path in reports if path.is_file()]
    if len(provenance) != 1 or provenance[0].get("action_source") != "future_state":
        raise ValueError("需要单份或合并数据的 future_state 来源记录")
    rows = pq.read_table(source / "meta/episodes").sort_by("episode_index").to_pylist()
    tasks = load_tasks(source).sort_values("task_index")
    if len(rows) != info.total_episodes or tasks["task_index"].tolist() != list(range(info.total_tasks)):
        raise ValueError("任务表或回合数与元数据不匹配")
    train, evaluation = split_episodes_by_task(
        range(len(rows)), [row["tasks"] for row in rows], eval_split, eval_split_strategy, eval_split_seed
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.tcp-") as work:
        stage = Path(work) / "dataset"
        repo_id = f"handumi/{output.name}"
        meta = LeRobotDatasetMetadata.create(
            repo_id=repo_id,
            root=stage,
            fps=info.fps,
            features=features,
            robot_type=info.robot_type,
            use_videos=False,
        )
        try:
            meta.save_episode_tasks(tasks.index.tolist())
            training = _write_data(source, info.data_path, rows, meta, set(train), workers)
        finally:
            meta.finalize()
        if meta.total_frames != info.total_frames - len(rows) or meta.total_episodes != len(rows):
            raise ValueError("转换后的回合数或帧数不符合预期")
        # 训练入口读取全局统计量，必须按相同的留出划分排除验证回合。
        meta.stats.update(aggregate_stats(training))
        write_stats(meta.stats, stage)
        fastumi = {
            "repo_id": repo_id,
            "source_dataset": str(source),
            "pose_frame": "episode_start_tcp",
            "training_pose_frame": "episode_start_tcp",
            "end_frame": "tcp",
            "tcp_definition": "gripper_grasp_center",
            "state_layout": "xyz_rotvec_gripper",
            "action_layout": "xyz_rotvec_gripper",
            "action_source": "future_state",
            "state_time_reference": "actual_tcp[t]",
            "action_time_reference": "actual_tcp[t+1]",
            "position_unit": "m",
            "rotation_unit": "rad",
            "gripper_mode": "normalized",
            "gripper_representation": "normalized_0_1",
            "fps": info.fps,
            "image_size": features[IMAGE]["shape"][:2],
            "image_preprocessing": "none",
        }
        report = {
            "source_dataset": str(source),
            "source_metadata": provenance[0],
            "source_episode_indices": list(range(len(rows))),
            "dropped_frames": len(rows),
            "total_frames": meta.total_frames,
            "total_episodes": meta.total_episodes,
            "eval_split": eval_split,
            "eval_split_strategy": eval_split_strategy,
            "eval_split_seed": eval_split_seed,
            "train_episodes": train,
            "eval_episodes": evaluation,
        }
        for name, data in (("fastumi", fastumi), ("handumi_tcp", report)):
            (stage / f"meta/{name}.json").write_text(
                json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        publish_dataset(stage, output)
    print(
        f"已转换 {len(rows)} 个回合、{meta.total_frames} 帧，训练 {len(train)}、验证 {len(evaluation)}。输出：{output}"
    )
    return output


def main() -> None:
    """解析命令行；默认划分与双卡训练配置保持一致。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("source", type=Path, help="RM75B LeRobot 关节数据集目录")
    parser.add_argument("--output", type=Path, help="输出目录，省略时在源目录名后追加 _tcp")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="并行转换回合的线程数，设为 1 时串行处理"
    )
    parser.add_argument("--eval-split", type=float, default=0.1, help="每个任务的验证回合比例")
    parser.add_argument(
        "--eval-split-strategy", choices=("random", "tail"), default="random", help="划分方式"
    )
    parser.add_argument("--eval-split-seed", type=int, default=1000, help="随机划分种子")
    try:
        convert(**vars(parser.parse_args()))
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
