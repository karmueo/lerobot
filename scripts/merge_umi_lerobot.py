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
"""合并父目录下多次采集的 LeRobot v3.0 UMI 关节数据，保留内嵌图像和原始回合边界。"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from tqdm import tqdm

from lerobot.utils.import_utils import _av_available, _datasets_available, require_package
from lerobot.utils.umi_record import JOINT_NAMES, publish_dataset

if TYPE_CHECKING or (_datasets_available and _av_available):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import split_episodes_by_task
    from lerobot.datasets.feature_utils import get_hf_features_from_features
    from lerobot.datasets.io_utils import (
        load_info,
        load_tasks,
        write_stats,
        write_table_one_row_group_per_episode,
    )
    from lerobot.datasets.utils import DatasetInfo

JOINT_KEYS = ("observation.state", "action")
Stats = dict[str, dict[str, np.ndarray]]


@dataclass
class Recording:
    """只预读小型元数据，分片中的图像在写入对应回合时再读取。"""

    root: Path
    info: DatasetInfo
    tasks: list[str]
    episodes: list[dict[str, Any]]
    action_source: str | None


def _read_recording(root: Path) -> Recording:
    """校验本地回合范围及任务编号，避免缺少文件时向 Hub 请求数据。"""
    info = load_info(root)
    if info.codebase_version != "v3.0" or info.total_episodes <= 0:
        raise ValueError(f"{root} 必须是非空的 LeRobot v3.0 数据集")
    if any(ft["dtype"] == "video" for ft in info.features.values()) or not any(
        ft["dtype"] == "image" for ft in info.features.values()
    ):
        raise ValueError(f"{root} 仅支持 Parquet 内嵌图像的关节数据")
    for key in JOINT_KEYS:
        ft = info.features.get(key, {})
        if ft.get("names") not in (JOINT_NAMES[:7], JOINT_NAMES) or ft.get("shape") != (len(ft["names"]),):
            raise ValueError(f"{root} 的 {key} 关节顺序或维度错误")
    if info.features["observation.state"] != info.features["action"]:
        raise ValueError(f"{root} 的状态与动作特征定义不一致")

    tasks = load_tasks(root).sort_values("task_index")
    if tasks["task_index"].tolist() != list(range(info.total_tasks)) or not tasks.index.is_unique:
        raise ValueError(f"{root} 的任务表异常")
    episodes = pq.read_table(root / "meta/episodes").sort_by("episode_index").to_pylist()
    start = 0
    for index, row in enumerate(episodes):
        if (
            row["episode_index"] != index
            or row["length"] <= 0
            or row["dataset_from_index"] != start
            or row["dataset_to_index"] != start + row["length"]
        ):
            raise ValueError(f"{root} 回合 {index} 的索引或帧范围异常")
        start += row["length"]
    if len(episodes) != info.total_episodes or start != info.total_frames:
        raise ValueError(f"{root} 的回合数或帧数与 info.json 不一致")

    # 标准 LeRobot 目录可能没有 UMI 附加信息，禁止将未知来源和已知来源混用。
    action_source = None
    for name in ("handumi_convert.json", "handumi_merge.json"):
        path = root / "meta" / name
        if path.is_file():
            action_source = json.loads(path.read_text(encoding="utf-8"))["action_source"]
            break
    return Recording(root, info, tasks.index.tolist(), episodes, action_source)


def _discover(source: Path) -> list[Recording]:
    """仅处理直接子目录；存在数据集痕迹但缺失元数据时必须报错。"""
    records: list[Recording] = []
    seen: dict[Path, Path] = {}
    for root in sorted(source.iterdir()):
        if not root.is_dir() or not ((root / "meta").exists() or (root / "data").exists()):
            continue
        # 允许链接到独立采集目录，但同一来源不能以多个别名参与划分。
        resolved = root.resolve(strict=True)
        if resolved in seen:
            raise ValueError(f"重复数据集：{root} 和 {seen[resolved]} 指向同一目录")
        seen[resolved] = root
        record = _read_recording(root)
        if records:
            first = records[0]
            for key in ("fps", "robot_type", "features"):
                if getattr(record.info, key) != getattr(first.info, key):
                    raise ValueError(f"{root} 和 {first.root} 的 {key} 不一致")
            if record.action_source != first.action_source:
                raise ValueError(f"{root} 和 {first.root} 的动作来源不一致")
        records.append(record)
    if len(records) < 2:
        raise ValueError(f"{source} 下至少需要两份 LeRobot 数据集")
    return records


def _write_episode(
    meta: LeRobotDatasetMetadata,
    table: pa.Table,
    row: dict[str, Any],
    task_map: np.ndarray,
    schema: pa.Schema,
) -> Stats:
    """重排全局编号，回合内时间、动作标签和 JPEG 字节保持原样。"""
    n = row["length"]
    frames: np.ndarray = np.arange(n, dtype=np.int64)
    if (
        len(table) != n
        or not np.array_equal(table["frame_index"], frames)
        or not np.array_equal(table["index"], frames + row["dataset_from_index"])
        or not np.all(table["episode_index"].to_numpy() == row["episode_index"])
        or not np.allclose(table["timestamp"], frames / meta.fps, rtol=0, atol=1e-4)
    ):
        raise ValueError("帧索引、回合编号或时间戳不匹配")
    task_ids = table["task_index"].to_numpy()
    if np.any(task_ids < 0) or np.any(task_ids >= len(task_map)):
        raise ValueError("帧任务编号越界")
    tasks = task_map[task_ids]
    if set(meta.tasks.index.take(np.unique(tasks))) != set(row["tasks"]):
        raise ValueError("任务表与回合任务不匹配")

    index, start = meta.total_episodes, meta.total_frames
    updates = {
        "index": frames + start,
        "episode_index": np.full(n, index, dtype=np.int64),
        "task_index": tasks,
    }
    for key, values in updates.items():
        table = table.set_column(table.schema.get_field_index(key), key, pa.array(values))
    # 按目标 schema 写回 Hugging Face 图像类型，不经 PIL 解码或 JPEG 重编码。
    table = table.select(schema.names).cast(schema)
    numeric = {}
    stats: Stats = {}
    for key, ft in meta.features.items():
        column = table[key]
        if ft["dtype"] == "image":
            payload = pc.struct_field(column, "bytes")
            if payload.null_count or pc.any(pc.equal(pc.binary_length(payload), 0)).as_py():
                raise ValueError(f"{key} 缺少内嵌图像")
            prefix = f"stats/{key}/"
            image_stats = {
                k.removeprefix(prefix): np.asarray(v) for k, v in row.items() if k.startswith(prefix)
            }
            if not {"min", "max", "mean", "std"}.issubset(image_stats):
                raise ValueError(f"{key} 缺少回合图像统计量")
            image_stats["count"] = np.array([n])
            stats[key] = image_stats
        elif ft["dtype"] != "string":
            values = column.to_numpy() if ft["shape"] == (1,) else np.stack(column.to_numpy())
            if not np.isfinite(values).all():
                raise ValueError(f"{key} 包含非有限数值")
            numeric[key] = values
    stats.update(compute_episode_stats(numeric, meta.features))

    chunk, file = divmod(index, meta.chunks_size)
    path = meta.root / meta.data_path.format(chunk_index=chunk, file_index=file)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table_one_row_group_per_episode(table, path)
    meta.save_episode(
        index,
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
    return stats


def _copy_recording(
    record: Recording, meta: LeRobotDatasetMetadata, train: set[int], progress: tqdm
) -> list[Stats]:
    """按 v3 的每回合一个行组读取，兼容多个回合共享同一分片。"""
    task_map = meta.tasks.loc[record.tasks, "task_index"].to_numpy()
    schema = get_hf_features_from_features(meta.features).arrow_schema
    training_stats = []

    def data_file(row: dict) -> Path:
        return record.root / record.info.data_path.format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )

    for path, group in groupby(record.episodes, data_file):
        rows = list(group)
        with pq.ParquetFile(path) as parquet:
            if parquet.num_row_groups != len(rows) or set(parquet.schema_arrow.names) != set(schema.names):
                raise ValueError(f"{path} 的回合行组或字段与元数据不一致")
            for i, row in enumerate(rows):
                index = meta.total_episodes
                try:
                    stats = _write_episode(meta, parquet.read_row_group(i), row, task_map, schema)
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    raise ValueError(f"{path} 回合 {row['episode_index']} 合并失败：{exc}") from exc
                if index in train:
                    training_stats.append({key: stats[key] for key in JOINT_KEYS})
                progress.update(row["length"])
    return training_stats


def merge(
    source: Path,
    output: Path | None = None,
    *,
    eval_split: float = 0.1,
    eval_split_strategy: Literal["random", "tail"] = "random",
    eval_split_seed: int = 1000,
) -> Path:
    """先确定合并后的训练回合，全部分片和统计量写入成功后再发布目录。"""
    require_package("datasets", extra="dataset")
    require_package("av", extra="dataset")
    started = perf_counter()
    source = source.expanduser().resolve(strict=True)
    output = output.expanduser().absolute() if output else source.with_name(f"merged_{source.name}")
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("请指定输入目录外尚不存在的输出目录")
    records = _discover(source)
    first = records[0]
    tasks = [ep["tasks"] for record in records for ep in record.episodes]
    train, evaluation = split_episodes_by_task(
        range(len(tasks)), tasks, eval_split, eval_split_strategy, eval_split_seed
    )
    train_set = set(train)
    total = sum(record.info.total_frames for record in records)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.merge-", dir=output.parent) as work:
        stage = Path(work) / "dataset"
        meta = LeRobotDatasetMetadata.create(
            repo_id=f"local/{output.name}",
            root=stage,
            fps=first.info.fps,
            features=first.info.features,
            robot_type=first.info.robot_type,
            use_videos=False,
        )
        sources = []
        training_stats = []
        try:
            meta.save_episode_tasks(list(dict.fromkeys(task for record in records for task in record.tasks)))
            with tqdm(total=total, unit="帧", desc="合并采集数据", dynamic_ncols=True) as progress:
                for record in records:
                    start = meta.total_episodes
                    training_stats.extend(_copy_recording(record, meta, train_set, progress))
                    sources.append(
                        {
                            "path": record.root.name,
                            "episode_range": [start, meta.total_episodes],
                            "total_frames": record.info.total_frames,
                        }
                    )
        finally:
            meta.finalize()
        if meta.total_frames != total or meta.total_episodes != len(tasks):
            raise ValueError("合并后的帧数或回合数不一致")
        # 训练入口会再次划分回合，但直接读取 stats.json，不能把验证帧混入关节统计。
        meta.stats.update(aggregate_stats(training_stats))
        write_stats(meta.stats, stage)
        report = {
            "action_source": first.action_source,
            "sources": sources,
            "eval_split": eval_split,
            "eval_split_strategy": eval_split_strategy,
            "eval_split_seed": eval_split_seed,
            "train_episodes": train,
            "eval_episodes": evaluation,
        }
        (stage / "meta/handumi_merge.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        publish_dataset(stage, output)
    print(
        f"已合并 {len(records)} 份数据，共 {len(tasks)} 个回合、{total} 帧，"
        f"训练 {len(train)} 个回合，验证 {len(evaluation)} 个回合，耗时 {perf_counter() - started:.1f} 秒。"
        f"输出目录：{output}"
    )
    return output


def main() -> None:
    """合并参数的默认值与 ACT 关节角训练示例保持一致。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("source", type=Path, help="包含多份 LeRobot 关节数据集的父目录")
    parser.add_argument("--output", type=Path, help="新目录，省略时在同级创建 merged_<输入目录名>")
    parser.add_argument("--eval-split", type=float, default=0.1, help="每个任务的验证回合比例")
    parser.add_argument(
        "--eval-split-strategy", choices=("random", "tail"), default="random", help="划分方式"
    )
    parser.add_argument("--eval-split-seed", type=int, default=1000, help="随机划分种子")
    try:
        merge(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
