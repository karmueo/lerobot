#!/usr/bin/env python
"""使用保存的回合划分评估七维 ACT，分别报告执行窗口与完整动作块误差。"""

import argparse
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
from lerobot.export.package import file_hash, load_policy, load_processors, read_json, write_json
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.umi_evaluation import (
    action_errors,
    build_windows,
    ensure_local_metadata,
    make_loader,
    prepare_batch,
    resolve_checkpoint,
    summarize,
    validate_split,
)


def summarize_windows(errors: dict[str, np.ndarray], windows: list[dict[str, int]]) -> dict[str, Any]:
    """对同一组锚点按总体、预测步和回合统计，数组维度为[窗口,步]。"""
    if not windows or any(value.ndim != 2 or len(value) != len(windows) for value in errors.values()):
        raise ValueError("Expected non-empty [windows, horizon] metrics")
    horizon = next(iter(errors.values())).shape[1]
    return {
        "overall": {key: summarize(value) for key, value in errors.items()},
        "per_step": {
            str(step): {key: summarize(value[:, step]) for key, value in errors.items()}
            for step in range(horizon)
        },
        "per_episode": {
            str(episode): {
                key: summarize(value[[i for i, window in enumerate(windows) if window["episode"] == episode]])
                for key, value in errors.items()
            }
            for episode in sorted({window["episode"] for window in windows})
        },
    }


@torch.inference_mode()
def evaluate_l1(
    policy: ACTPolicy, loader: DataLoader, cameras: Sequence[str], rename: dict[str, str], pre: Any
) -> dict[str, Any]:
    """全验证集按有效动作元素加权；与训练面板的 batch 标量平均分别标注。"""
    total, count = 0.0, 0
    for raw in loader:
        batch = prepare_batch(raw, cameras, rename, pre)
        prediction = policy.predict_action_chunk(batch)
        mask = (~batch["action_is_pad"]).unsqueeze(-1).expand_as(prediction)
        total += float((prediction - batch["action"]).abs().masked_select(mask).double().sum())
        count += int(mask.sum())
    if not count or not np.isfinite(total):
        raise ValueError("Empty or non-finite validation L1")
    return {"value": total / count, "valid_elements": count, "aggregation": "valid_action_element_mean"}


@torch.inference_mode()
def evaluate_actions(
    policy: ACTPolicy,
    loader: DataLoader,
    windows: list[dict[str, int]],
    cameras: Sequence[str],
    rename: dict[str, str],
    pre: Any,
    post: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """每窗只预测一次完整块，前缀用于执行窗口，禁止 padding 或历史偏移。"""
    collected: dict[str, list[np.ndarray]] = {key: [] for key in ("position_m", "rotation_rad", "gripper")}
    predictions: list[dict[str, Any]] = []
    offset = 0
    for raw in loader:
        size = len(raw["index"])
        expected = windows[offset : offset + size]
        if raw["index"].tolist() != [w["anchor"] for w in expected] or raw["episode_index"].tolist() != [
            w["episode"] for w in expected
        ]:
            raise ValueError("Dataloader windows disagree with evaluation manifest")
        if raw["action_is_pad"].any():
            raise ValueError("Complete ACT window unexpectedly contains padding")
        target = raw["action"].clone()
        pre.reset()
        post.reset()
        policy.reset()
        batch = prepare_batch(raw, cameras, rename, pre)
        actual = post(policy.predict_action_chunk(batch)).cpu()
        for key, value in action_errors(target, actual).items():
            collected[key].append(value.numpy())
        predictions.extend(
            {**window, "action": action} for window, action in zip(expected, actual.tolist(), strict=True)
        )
        offset += size
    if offset != len(windows):
        raise ValueError("Not all saved windows were evaluated")
    errors = {key: np.concatenate(values) for key, values in collected.items()}
    return {
        "executed": summarize_windows(
            {key: value[:, : policy.config.n_action_steps] for key, value in errors.items()}, windows
        ),
        "full_chunk": summarize_windows(errors, windows),
    }, predictions


def evaluate(
    checkpoint: Path, output_dir: Path, device: str = "cuda:0", num_workers: int = 4
) -> dict[str, Any]:
    """严格读取本地 checkpoint 和划分；保留模型、数据与采样清单的可复核身份。"""
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    model_dir, split_path = resolve_checkpoint(checkpoint)
    training = read_json(model_dir / "train_config.json")
    root, repo_id, episodes = validate_split(read_json(split_path), training)
    output = output_dir.expanduser().resolve()
    for protected in (root, model_dir):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Output must not overlap dataset or checkpoint")
    if output.exists():
        raise FileExistsError(output)
    ensure_local_metadata(root)
    units = read_json(root / "meta/fastumi.json")
    required = {
        "position_unit": "m",
        "rotation_unit": "rad",
        "gripper_representation": "normalized_0_1",
        "action_layout": "xyz_rotvec_gripper",
        "pose_frame": "episode_start_tcp",
    }
    if any(units.get(key) != value for key, value in required.items()):
        raise ValueError(f"Expected dataset conventions: {required}")
    policy = load_policy(model_dir, device)
    if not isinstance(policy, ACTPolicy):
        raise ValueError("This evaluator supports ACT only")
    cfg = policy.config
    if (
        cfg.action_feature is None
        or cfg.action_feature.shape != (7,)
        or cfg.robot_state_feature is None
        or cfg.robot_state_feature.shape != (7,)
    ):
        raise ValueError("Expected seven-dimensional state and action")
    pre, post = load_processors(model_dir, cfg, device)
    rename = training.get("rename_map", {})
    if not isinstance(rename, dict):
        raise ValueError("Invalid checkpoint rename_map")
    # 防止底层数据集在本地文件缺失时自动访问 Hub 或修改数据目录。
    with (
        patch.object(
            LeRobotDatasetMetadata,
            "_pull_from_repo",
            side_effect=FileNotFoundError("Offline metadata missing"),
        ),
        patch.object(LeRobotDataset, "_download", side_effect=FileNotFoundError("Offline dataset missing")),
    ):
        meta = LeRobotDatasetMetadata(repo_id, root=root)
        if any(episode >= meta.total_episodes for episode in episodes):
            raise ValueError("Evaluation episode is outside dataset")
        dataset = LeRobotDataset(
            repo_id,
            root=root,
            episodes=episodes,
            delta_timestamps=resolve_delta_timestamps(cfg, meta, rename_map=rename),
            image_transforms=None,
            video_backend=training["dataset"].get("video_backend", "torchcodec"),
            return_uint8=True,
            tolerance_s=training.get("tolerance_s", 1e-4),
        )
    mapping = dataset.absolute_to_relative_idx
    if mapping is None:
        raise ValueError("Evaluation dataset lacks index mapping")
    # 完整评估窗口须包含真实历史帧。
    windows = build_windows(
        meta.episodes, episodes, mapping, n_obs_steps=cfg.n_obs_steps, n_action_steps=cfg.chunk_size
    )
    loss = evaluate_l1(
        policy,
        make_loader(dataset, batch_size=32, num_workers=num_workers, device=device),
        meta.camera_keys,
        rename,
        pre,
    )
    actions, predictions = evaluate_actions(
        policy,
        make_loader(
            Subset(dataset, [w["relative_index"] for w in windows]),
            batch_size=16,
            num_workers=num_workers,
            device=device,
        ),
        windows,
        meta.camera_keys,
        rename,
        pre,
        post,
    )
    result = {"normalized_l1": loss, "action_errors": actions}
    output.mkdir(parents=True)
    write_json(
        output / "manifest.json",
        {
            "checkpoint": str(model_dir),
            "checkpoint_file_sha256": {
                p.name: file_hash(p) for p in model_dir.iterdir() if p.suffix in {".json", ".safetensors"}
            },
            "split_manifest_sha256": file_hash(split_path),
            "dataset_root": str(root),
            "dataset_repo_id": repo_id,
            "eval_episodes": episodes,
            "windows": windows,
            "chunk_size": cfg.chunk_size,
            "n_action_steps": cfg.n_action_steps,
            "device": device,
            "loss_note": "Valid-element weighted normalized L1; training validation uses batch-mean aggregation.",
        },
    )
    write_json(output / "results.json", result)
    write_json(output / "predictions.json", predictions)
    print(f"Evaluated {len(episodes)} episodes / {len(windows)} windows: {output}", flush=True)
    return result


def main() -> None:
    """解析离线评估参数，不更改 checkpoint 或数据集。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output_dir, args.device, args.num_workers)


if __name__ == "__main__":
    main()
