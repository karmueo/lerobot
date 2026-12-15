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
"""在保存的验证 episode 上评估 HandUMI 去噪损失和实际执行动作。

示例::

    uv run --locked --extra diffusion --extra training python scripts/eval_dp_handumi_tcp.py \
        --checkpoint outputs/train/EXPERIMENT/checkpoints/best \
        --output-dir outputs/eval/EXPERIMENT --device cuda:0

传入 step 目录时依据训练配置中的 ``eval_use_ema`` 选择权重，并在输出中记录；
也可直接传入 ``pretrained_model`` 或 ``pretrained_model_ema`` 明确选择。
观测窗口长度从检查点读取，用于选择采样窗口和对齐动作标签。
``predictions.json`` 按种子、回合和全局锚点帧记录反归一化后的 8 步动作。
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.export.package import file_hash, load_policy, load_processors, read_json, write_json
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.transforms.image_resize import LetterboxImageTransform
from lerobot.utils.random_utils import seeded_context
from lerobot.utils.umi_evaluation import (
    action_errors as action_errors,
    build_windows as build_windows,
    ensure_local_metadata as ensure_local_metadata,
    make_loader as make_loader,
    prepare_batch as prepare_batch,
    resolve_checkpoint as resolve_checkpoint,
    summarize as summarize,
    validate_split as validate_split,
)

EVAL_SEEDS = (0, 1, 2)
WINDOWS_PER_EPISODE = 8
ACTION_BATCH_SIZE = 16
LOSS_BATCH_SIZE = 128


def summarize_actions(errors: dict[str, np.ndarray], windows: list[dict[str, int]]) -> dict[str, Any]:
    """按种子、episode 和执行步汇总全部样本，不按表现挑选采样。"""
    count = len(windows)
    expected = (len(EVAL_SEEDS), count, 8)
    if any(value.shape != expected for value in errors.values()):
        raise ValueError(f"Expected metric arrays shaped {expected}")
    episodes = sorted({item["episode"] for item in windows})

    def metrics(selector: tuple[Any, ...]) -> dict[str, Any]:
        return {name: summarize(value[selector]) for name, value in errors.items()}

    return {
        "overall": metrics((slice(None), slice(None), slice(None))),
        "first_step": metrics((slice(None), slice(None), 0)),
        "per_step": {str(step): metrics((slice(None), slice(None), step)) for step in range(8)},
        "per_seed": {
            str(seed): metrics((index, slice(None), slice(None))) for index, seed in enumerate(EVAL_SEEDS)
        },
        "per_episode": {
            str(episode): metrics(
                (
                    slice(None),
                    [i for i, item in enumerate(windows) if item["episode"] == episode],
                    slice(None),
                )
            )
            for episode in episodes
        },
    }


@torch.inference_mode()
def evaluate_losses(
    policy: DiffusionPolicy, loader: DataLoader, camera_keys: Sequence[str], rename: dict[str, str], pre: Any
) -> dict[str, Any]:
    """逐种子评估整个验证集；按样本加权，避免末批放大权重。"""
    results = {}
    counts = []
    for seed in EVAL_SEEDS:
        total, count = 0.0, 0
        with seeded_context(seed):
            for batch in loader:
                size = len(batch["episode_index"])
                loss, _ = policy(prepare_batch(batch, camera_keys, rename, pre))
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite validation loss for seed {seed}")
                total += float(loss.item()) * size
                count += size
        if not count:
            raise ValueError("Validation data loader is empty")
        results[str(seed)] = total / count
        counts.append(count)
        print(f"Validation loss seed={seed}: {results[str(seed)]:.8f} ({count} frames)", flush=True)
    if len(set(counts)) != 1:
        raise ValueError("Validation sample counts differ between seeds")
    return {
        "mean": float(np.mean(list(results.values()))),
        "per_seed": results,
        "samples_per_seed": counts[0],
    }


@torch.inference_mode()
def evaluate_actions(
    policy: DiffusionPolicy,
    loader: DataLoader,
    windows: list[dict[str, int]],
    camera_keys: Sequence[str],
    rename: dict[str, str],
    pre: Any,
    post: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """评估实际执行的 8 步动作，并导出同一批反归一化预测。"""
    # 动作标签从最早观测帧开始，跳过历史帧才能与当前时刻起的预测对齐。
    start = policy.config.n_obs_steps - 1
    execution = slice(start, start + policy.config.n_action_steps)
    collected: dict[str, list[np.ndarray]] = {name: [] for name in ("position_m", "rotation_rad", "gripper")}
    predictions: list[dict[str, Any]] = []
    for seed in EVAL_SEEDS:
        seed_errors: dict[str, list[np.ndarray]] = {name: [] for name in collected}
        offset = 0
        with seeded_context(seed):
            for batch in loader:
                size = len(batch["episode_index"])
                expected = windows[offset : offset + size]
                actual_indices = batch["index"].tolist()
                actual_episodes = batch["episode_index"].tolist()
                if actual_indices != [item["anchor"] for item in expected] or actual_episodes != [
                    item["episode"] for item in expected
                ]:
                    raise ValueError("Dataloader returned windows outside the saved evaluation manifest")
                if batch["action_is_pad"][:, execution].any():
                    raise ValueError("Execution window unexpectedly contains padded actions")
                for key in ("observation.state_is_pad", *(f"{key}_is_pad" for key in camera_keys)):
                    if key in batch and batch[key].any():
                        raise ValueError(f"Observation window unexpectedly contains padding: {key}")
                # 预处理器可能就地修改数据，必须先复制物理单位标签。
                target = batch["action"][:, execution].clone()
                prepared = prepare_batch(batch, camera_keys, rename, pre)
                policy.reset()
                predicted = post(policy.predict_action_chunk(prepared)).cpu()
                for name, value in action_errors(target, predicted).items():
                    seed_errors[name].append(value.numpy())
                # 使用已校验的全局帧索引，避免跨机器比较时依赖子集内的位置。
                predictions.extend(
                    {"seed": seed, "episode": episode, "anchor": anchor, "action": action}
                    for episode, anchor, action in zip(
                        actual_episodes, actual_indices, predicted.tolist(), strict=True
                    )
                )
                offset += size
        if offset != len(windows):
            raise ValueError(f"Expected {len(windows)} windows, evaluated {offset}")
        for name, values in seed_errors.items():
            collected[name].append(np.concatenate(values, axis=0))
        print(f"Action sampling seed={seed}: {offset} windows", flush=True)
    metrics = summarize_actions({name: np.stack(values) for name, values in collected.items()}, windows)
    return metrics, predictions


def evaluate(checkpoint: Path, output_dir: Path, device: str, num_workers: int) -> dict[str, Any]:
    """从本地检查点和固定划分计算可复核的验证结果。"""
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    model_dir, split_path = resolve_checkpoint(checkpoint)
    training = read_json(model_dir / "train_config.json")
    split = read_json(split_path)
    root, repo_id, episodes = validate_split(split, training)
    output = output_dir.expanduser().resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Output directory must not overlap the dataset")
    if output.is_relative_to(model_dir) or model_dir.is_relative_to(output):
        raise ValueError("Output directory must not overlap the checkpoint")
    ensure_local_metadata(root)
    units = read_json(root / "meta/fastumi.json")
    expected_units = {
        "position_unit": "m",
        "rotation_unit": "rad",
        "gripper_representation": "normalized_0_1",
        "action_layout": "xyz_rotvec_gripper",
    }
    if any(units.get(key) != value for key, value in expected_units.items()):
        raise ValueError(f"Dataset does not specify required physical units/layout: {expected_units}")

    policy = load_policy(model_dir, device)
    if not isinstance(policy, DiffusionPolicy):
        raise ValueError("This evaluator supports Diffusion Policy only")
    cfg = policy.config
    if (cfg.horizon, cfg.n_action_steps, cfg.use_relative_pose) != (16, 8, False):
        raise ValueError("Expected horizon=16, n_action_steps=8 and absolute TCP action")
    # 当前时刻起的执行窗口必须完整落在从最早观测帧开始的预测窗口内。
    if not 1 <= cfg.n_obs_steps <= cfg.horizon - cfg.n_action_steps + 1:
        raise ValueError("Observation window leaves insufficient room for the execution window")
    action_feature = cfg.action_feature
    if action_feature is None or action_feature.shape != (7,):
        raise ValueError("Expected 7-dimensional TCP actions")
    if (
        cfg.noise_scheduler_type != "DDPM"
        or cfg.num_train_timesteps != 100
        or cfg.num_inference_steps not in (None, 100)
    ):
        raise ValueError("Expected DDPM with 100 train and inference steps")
    pre, post = load_processors(model_dir, cfg, device)
    rename = training.get("rename_map", {})
    if not isinstance(rename, dict):
        raise ValueError("Invalid checkpoint rename_map")

    # 本地读取失败必须立即报错，禁止 LeRobotDataset 自动从 Hub 下载到数据目录。
    with (
        patch.object(
            LeRobotDatasetMetadata,
            "_pull_from_repo",
            side_effect=FileNotFoundError("Offline metadata missing"),
        ),
        patch.object(
            LeRobotDataset, "_download", side_effect=FileNotFoundError("Offline dataset files missing")
        ),
    ):
        meta = LeRobotDatasetMetadata(repo_id, root=root)
        if any(ep >= meta.total_episodes for ep in episodes):
            raise ValueError("Manifest references an episode outside the dataset")
        delta = resolve_delta_timestamps(cfg, meta, rename_map=rename)
        dataset_cfg = training["dataset"]
        dataset = LeRobotDataset(
            repo_id,
            root=root,
            episodes=episodes,
            delta_timestamps=delta,
            # 与训练验证集一致，在组批前缩小原图。处理器收到目标尺寸时不会二次插值。
            image_transforms=(
                LetterboxImageTransform(cfg.resize_shape)
                if cfg.resize_mode == "letterbox" and cfg.resize_shape is not None
                else None
            ),
            video_backend=dataset_cfg.get("video_backend", "torchcodec"),
            return_uint8=True,
            depth_output_unit=dataset_cfg.get("depth_output_unit", "mm"),
            tolerance_s=training.get("tolerance_s", 1e-4),
        )
    absolute_to_relative = dataset.absolute_to_relative_idx
    if absolute_to_relative is None:
        raise ValueError("Selected evaluation dataset lacks an index mapping")
    windows = build_windows(
        meta.episodes,
        episodes,
        absolute_to_relative,
        n_obs_steps=cfg.n_obs_steps,
        n_action_steps=cfg.n_action_steps,
    )
    valid_sampler = EpisodeAwareSampler(
        meta.episodes["dataset_from_index"],
        meta.episodes["dataset_to_index"],
        episode_indices_to_use=episodes,
        drop_n_first_frames=getattr(cfg, "drop_n_first_frames", 0),
        drop_n_last_frames=getattr(cfg, "drop_n_last_frames", 0),
        absolute_to_relative_idx=absolute_to_relative,
    )
    loss_loader = make_loader(
        dataset, batch_size=LOSS_BATCH_SIZE, num_workers=num_workers, device=device, sampler=valid_sampler
    )
    action_loader = make_loader(
        Subset(dataset, [item["relative_index"] for item in windows]),
        batch_size=ACTION_BATCH_SIZE,
        num_workers=num_workers,
        device=device,
    )
    print(f"Evaluating {model_dir} on {len(episodes)} held-out episodes", flush=True)
    loss = evaluate_losses(policy, loss_loader, meta.camera_keys, rename, pre)
    actions, predictions = evaluate_actions(
        policy, action_loader, windows, meta.camera_keys, rename, pre, post
    )
    assets = sorted(
        path for path in model_dir.iterdir() if path.is_file() and path.suffix in {".json", ".safetensors"}
    )
    identity = {
        "checkpoint": str(model_dir),
        "checkpoint_file_sha256": {path.name: file_hash(path) for path in assets},
        "split_manifest_sha256": file_hash(split_path),
        "dataset_root": str(root),
        "dataset_repo_id": repo_id,
        "eval_episodes": episodes,
        "windows": windows,
        "seeds": list(EVAL_SEEDS),
        "n_obs_steps": cfg.n_obs_steps,
        "action_batch_size": ACTION_BATCH_SIZE,
        "loss_batch_size": LOSS_BATCH_SIZE,
        "scheduler": dict(policy.diffusion.noise_scheduler.config),
        "inference_steps": policy.diffusion.num_inference_steps,
        "device": device,
    }
    result = {"eval_loss": loss, "action_errors": actions}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", identity)
    write_json(output / "results.json", result)
    write_json(output / "predictions.json", predictions)
    print(
        json.dumps({"checkpoint": str(model_dir), "eval_loss": loss, "actions": actions["overall"]}, indent=2)
    )
    return result


def main() -> None:
    """解析命令行；将评估结果、采样清单和逐窗口预测保存为 JSON。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output_dir, args.device, args.num_workers)


if __name__ == "__main__":
    main()
