#!/usr/bin/env python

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
"""UMI 离线评估的本地检查、完整选窗及物理指标；不依赖策略模型。"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from lerobot.processor.relative_pose_processor import axis_angle_to_matrix
from lerobot.processor.rename_processor import rename_batch_keys

WINDOWS_PER_EPISODE = 8


def read_json(path: Path) -> Any:
    """只读取本地 JSON，不触发模型加载或 Hub 访问。"""
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_checkpoint(checkpoint: Path) -> tuple[Path, Path]:
    """返回策略目录和划分清单；step 目录按当时的 best 权重类型选择。"""
    checkpoint = checkpoint.expanduser().resolve(strict=True)
    if not checkpoint.is_dir():
        raise NotADirectoryError(checkpoint)
    if (checkpoint / "config.json").is_file():
        model_dir = checkpoint
    else:
        live_dir = checkpoint / "pretrained_model"
        training = read_json(live_dir / "train_config.json")
        model_dir = checkpoint / (
            "pretrained_model_ema" if training.get("eval_use_ema") else "pretrained_model"
        )
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Selected model directory is missing: {model_dir}")
    manifest = next(
        (
            candidate
            for candidate in (model_dir / "split_manifest.json", model_dir.parent / "split_manifest.json")
            if candidate.is_file()
        ),
        None,
    )
    if manifest is None:
        raise FileNotFoundError(f"Checkpoint has no split_manifest.json: {model_dir}")
    return model_dir, manifest


def validate_split(manifest: dict[str, Any], training: dict[str, Any]) -> tuple[Path, str, list[int]]:
    """拒绝来源不一致、重复或与训练集重叠的验证 episode。"""
    if manifest.get("version") != 1:
        raise ValueError("Unsupported split manifest version")
    dataset = manifest.get("dataset", {})
    saved_dataset = training.get("dataset", {})
    root_value = dataset.get("root")
    if not isinstance(root_value, str) or not root_value:
        raise ValueError("Split manifest must identify a local dataset root")
    root = Path(root_value).expanduser().resolve(strict=True)
    if not root.is_dir() or not saved_dataset.get("root"):
        raise ValueError("A local dataset root is required")
    if root != Path(saved_dataset["root"]).expanduser().resolve(strict=True):
        raise ValueError("Checkpoint and split manifest dataset roots differ")
    repo_id = dataset.get("repo_id")
    if not isinstance(repo_id, str) or repo_id != saved_dataset.get("repo_id"):
        raise ValueError("Checkpoint and split manifest dataset identifiers differ")
    train, evaluation = manifest.get("train_episodes"), manifest.get("eval_episodes")
    if not isinstance(train, list) or not isinstance(evaluation, list):
        raise ValueError("Split manifest must contain train and eval episode lists")
    for label, episodes in (("train", train), ("eval", evaluation)):
        if not episodes or any(type(ep) is not int or ep < 0 for ep in episodes):
            raise ValueError(f"Invalid {label} episode list")
        if len(set(episodes)) != len(episodes):
            raise ValueError(f"Duplicate {label} episode")
    if set(train) & set(evaluation):
        raise ValueError("Training and evaluation episode lists overlap")
    return root, repo_id, sorted(evaluation)


def ensure_local_metadata(root: Path) -> None:
    """先验证本地元数据，禁止底层数据集缺文件时写回或从 Hub 下载。"""
    required = [root / "meta/info.json", root / "meta/stats.json", root / "meta/tasks.parquet"]
    if not list((root / "meta/episodes").rglob("*.parquet")):
        required.append(root / "meta/episodes")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Local metadata is incomplete: {missing}")


def build_windows(
    episode_rows: Sequence[Mapping[str, Any]],
    eval_episodes: Sequence[int],
    absolute_to_relative: Mapping[int, int],
    *,
    n_obs_steps: int,
    windows_per_episode: int = WINDOWS_PER_EPISODE,
    n_action_steps: int = 8,
) -> list[dict[str, int]]:
    """按原始帧索引等间隔选窗，保证历史观测和执行窗口均无补帧。"""
    if windows_per_episode < 1 or n_obs_steps < 1 or n_action_steps < 1:
        raise ValueError("Window counts and horizons must be positive")
    result = []
    for episode in sorted(eval_episodes):
        if episode < 0 or episode >= len(episode_rows):
            raise ValueError(f"Invalid evaluation episode: {episode}")
        row = episode_rows[episode]
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        low, high = start + n_obs_steps - 1, end - n_action_steps
        if high - low + 1 < windows_per_episode:
            raise ValueError(f"Episode {episode} is too short for {windows_per_episode} distinct windows")
        for index in np.linspace(low, high, windows_per_episode, dtype=np.int64):
            absolute_index = int(index)
            if absolute_index not in absolute_to_relative:
                raise ValueError(f"Missing frame {absolute_index} from episode {episode}")
            result.append(
                {
                    "episode": episode,
                    "anchor": absolute_index,
                    "relative_index": absolute_to_relative[absolute_index],
                }
            )
    return result


def action_errors(reference: Tensor, actual: Tensor) -> dict[str, Tensor]:
    """计算 7D 物理动作的平移欧氏距离、SO(3) 测地角和夹爪绝对误差。"""
    if reference.shape != actual.shape or reference.ndim != 3 or reference.shape[-1] != 7:
        raise ValueError(f"Expected equal [batch, horizon, 7] actions, got {reference.shape}, {actual.shape}")
    if not torch.isfinite(reference).all() or not torch.isfinite(actual).all():
        raise ValueError("Non-finite action value")
    target = reference.detach().to(device="cpu", dtype=torch.float64)
    prediction = actual.detach().to(device="cpu", dtype=torch.float64)
    target_rotation = axis_angle_to_matrix(target[..., 3:6])
    prediction_rotation = axis_angle_to_matrix(prediction[..., 3:6])
    relative_rotation = target_rotation.transpose(-1, -2) @ prediction_rotation
    cosine = ((relative_rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return {
        "position_m": torch.linalg.vector_norm(target[..., :3] - prediction[..., :3], dim=-1),
        "rotation_rad": torch.acos(cosine),
        "gripper": (target[..., 6] - prediction[..., 6]).abs(),
    }


def summarize(values: np.ndarray) -> dict[str, float]:
    """同时给均值和尾部误差，避免少量异常被平均值掩盖。"""
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Cannot summarize empty or non-finite errors")
    return {"mean": float(np.mean(values)), "p95": float(np.percentile(values, 95))}


def prepare_batch(
    raw: dict[str, Any], camera_keys: Sequence[str], rename_map: dict[str, str], preprocessor: Any
) -> Any:
    """与训练相同地缩放图像、应用字段重命名和保存的预处理器。"""
    batch = dict(raw)
    for key in camera_keys:
        if key in batch and batch[key].dtype == torch.uint8:
            batch[key] = batch[key].to(dtype=torch.float32) / 255.0
    return preprocessor(rename_batch_keys(batch, rename_map))


def make_loader(
    dataset: Any, *, batch_size: int, num_workers: int, device: str, sampler: Any = None
) -> DataLoader:
    """使用独立生成器，数据读取不消费策略模型的随机数。"""
    options: dict[str, Any] = {}
    if num_workers:
        options.update(multiprocessing_context="spawn", persistent_workers=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(0),
        pin_memory=torch.device(device).type == "cuda",
        drop_last=False,
        **options,
    )
