#!/usr/bin/env python
"""在保存的 HandUMI 验证回合上复核 SmolVLA 的七维 TCP 预测误差。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from lerobot.configs import FeatureType, NormalizationMode, PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.export.package import file_hash, write_json
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.utils.import_utils import _transformers_available, require_package
from lerobot.utils.random_utils import seeded_context
from lerobot.utils.umi_evaluation import (
    action_errors,
    build_windows,
    ensure_local_metadata,
    make_loader,
    prepare_batch,
    read_json,
    resolve_checkpoint,
    summarize,
    validate_split,
)

if TYPE_CHECKING or _transformers_available:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

EVAL_SEEDS = (0, 1, 2)


def validate_processors(pre: Any, post: Any, cfg: SmolVLAConfig) -> None:
    """拒绝缺失或错误的七维统计量，避免归一化步骤静默透传原始数据。"""
    if not cfg.input_features or not cfg.output_features:
        raise ValueError("Checkpoint has no resolved input/output features")
    action_stats = []
    for pipeline, features in (
        (pre, {**cfg.input_features, **cfg.output_features}),
        (post, cfg.output_features),
    ):
        for name, feature in features.items():
            if feature.type not in (FeatureType.STATE, FeatureType.ACTION):
                continue
            matching = [step for step in pipeline.steps if name in getattr(step, "features", {})]
            if (
                len(matching) != 1
                or matching[0].features[name] != feature
                or matching[0].norm_map.get(feature.type) != NormalizationMode.MEAN_STD
            ):
                raise ValueError(f"Expected one MEAN_STD processor for {name}")
            if cfg.normalization_mapping.get(feature.type) != NormalizationMode.MEAN_STD:
                raise ValueError(f"Unexpected checkpoint normalization for {name}")
            # state_dict 是已恢复的权威统计，不能用数据集统计掩盖保存产物不完整的问题。
            stats = matching[0].state_dict()
            for stat in ("mean", "std"):
                value = stats.get(f"{name}.{stat}")
                if (
                    not isinstance(value, torch.Tensor)
                    or tuple(value.shape) != feature.shape
                    or not torch.isfinite(value).all()
                    or (stat == "std" and (value < 0).any())
                ):
                    raise ValueError(f"Missing or invalid saved statistic: {name}.{stat}")
            if name == "action":
                action_stats.append(stats)
    if len(action_stats) != 2 or any(
        not torch.equal(action_stats[0][f"action.{stat}"], action_stats[1][f"action.{stat}"])
        for stat in ("mean", "std")
    ):
        raise ValueError("Pre/post action normalization statistics differ")


def summarize_actions(
    errors: dict[str, np.ndarray], windows: list[dict[str, int]], seeds: Sequence[int]
) -> dict[str, Any]:
    """按全部种子、回合及预测步汇总 [种子,窗口,预测步]，不挑选最佳采样。"""
    if not windows or not errors or not seeds:
        raise ValueError("Empty evaluation metrics")
    shape = next(iter(errors.values())).shape
    if len(shape) != 3 or shape[:2] != (len(seeds), len(windows)) or shape[2] < 1:
        raise ValueError("Expected metrics shaped [seeds, windows, horizon]")
    if any(value.shape != shape for value in errors.values()):
        raise ValueError("Metric shapes differ")

    def metrics(selector: tuple[Any, ...]) -> dict[str, Any]:
        """统一均值与p95口径，末批和不同种子不单独赋予额外权重。"""
        return {name: summarize(value[selector]) for name, value in errors.items()}

    return {
        "overall": metrics((slice(None), slice(None), slice(None))),
        "per_seed": {str(seed): metrics((i, slice(None), slice(None))) for i, seed in enumerate(seeds)},
        "per_step": {str(step): metrics((slice(None), slice(None), step)) for step in range(shape[2])},
        "per_episode": {
            str(episode): metrics(
                (
                    slice(None),
                    [i for i, window in enumerate(windows) if window["episode"] == episode],
                    slice(None),
                )
            )
            for episode in sorted({window["episode"] for window in windows})
        },
    }


@torch.inference_mode()
def evaluate_actions(
    policy: SmolVLAPolicy,
    loader: DataLoader,
    windows: list[dict[str, int]],
    cameras: Sequence[str],
    rename: dict[str, str],
    pre: Any,
    post: Any,
    *,
    seeds: Sequence[int] = EVAL_SEEDS,
    mixed_precision: str = "no",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """每窗每种子只预测一次50步，前10步直接取前缀，不套用DP的历史偏移。"""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation seeds must be non-empty and distinct")
    if mixed_precision not in ("no", "bf16", "fp16"):
        raise ValueError("Unsupported mixed_precision")
    device_type = torch.device(policy.config.device).type
    dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float16
    collected: dict[str, list[np.ndarray]] = {key: [] for key in ("position_m", "rotation_rad", "gripper")}
    predictions: list[dict[str, Any]] = []
    for seed in seeds:
        errors: dict[str, list[np.ndarray]] = {key: [] for key in collected}
        offset = 0
        with seeded_context(seed):
            for raw in loader:
                size = len(raw["index"])
                expected = windows[offset : offset + size]
                if raw["index"].tolist() != [w["anchor"] for w in expected] or raw[
                    "episode_index"
                ].tolist() != [w["episode"] for w in expected]:
                    raise ValueError("Dataloader windows disagree with evaluation manifest")
                for key in ("action_is_pad", "observation.state_is_pad", *(f"{k}_is_pad" for k in cameras)):
                    if key in raw and raw[key].any():
                        raise ValueError(f"Complete SmolVLA window contains padding: {key}")
                target = raw["action"].clone()
                pre.reset()
                post.reset()
                policy.reset()
                batch = prepare_batch(raw, cameras, rename, pre)
                # 与训练精度一致；离线评估不重新计算或替换保存的归一化统计。
                autocast = (
                    torch.autocast(device_type=device_type, dtype=dtype)
                    if mixed_precision != "no"
                    else nullcontext()
                )
                with autocast:
                    actual = post(policy.predict_action_chunk(batch)).float().cpu()
                if actual.shape[1:] != (policy.config.chunk_size, 7):
                    raise ValueError(f"Expected complete seven-dimensional action chunk, got {actual.shape}")
                for key, value in action_errors(target, actual).items():
                    errors[key].append(value.numpy())
                predictions.extend(
                    {"seed": seed, **window, "action": action}
                    for window, action in zip(expected, actual.tolist(), strict=True)
                )
                offset += size
        if not windows or offset != len(windows):
            raise ValueError(f"Expected {len(windows)} windows, evaluated {offset}")
        for key, values in errors.items():
            collected[key].append(np.concatenate(values))
        print(f"Action sampling seed={seed}: {offset} windows", flush=True)
    stacked = {key: np.stack(values) for key, values in collected.items()}
    return {
        "executed": summarize_actions(
            {key: value[:, :, : policy.config.n_action_steps] for key, value in stacked.items()},
            windows,
            seeds,
        ),
        "full_chunk": summarize_actions(stacked, windows, seeds),
    }, predictions


def evaluate(
    checkpoint: Path,
    output_dir: Path,
    device: str = "cuda:0",
    num_workers: int = 4,
    batch_size: int = 8,
) -> dict[str, Any]:
    """只读加载本地模型与验证数据，将可复核清单和物理指标写入新目录。"""
    require_package("transformers", extra="smolvla")
    if num_workers < 0 or batch_size < 1:
        raise ValueError("num_workers must be non-negative and batch_size positive")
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
    expected_units = {
        "position_unit": "m",
        "rotation_unit": "rad",
        "gripper_representation": "normalized_0_1",
        "state_layout": "xyz_rotvec_gripper",
        "action_layout": "xyz_rotvec_gripper",
        "pose_frame": "episode_start_tcp",
    }
    units = read_json(root / "meta/fastumi.json")
    if any(units.get(key) != value for key, value in expected_units.items()):
        raise ValueError(f"Expected dataset conventions: {expected_units}")
    cfg = PreTrainedConfig.from_pretrained(model_dir, local_files_only=True)
    if not isinstance(cfg, SmolVLAConfig):
        raise ValueError("This evaluator supports SmolVLA only")
    if (
        cfg.robot_state_feature is None
        or cfg.robot_state_feature.shape != (7,)
        or cfg.action_feature is None
        or cfg.action_feature.shape != (7,)
        or cfg.n_obs_steps != 1
        or not cfg.use_cache
        or not 1 <= cfg.n_action_steps <= cfg.chunk_size
        or cfg.adapt_to_pi_aloha
        or cfg.use_delta_joint_actions_aloha
        or cfg.rtc_config is not None
    ):
        raise ValueError("Expected seven-dimensional TCP actions, one observation, KV cache and no Aloha/RTC")
    cfg.device = device
    policy = SmolVLAPolicy.from_pretrained(model_dir, config=cfg, local_files_only=True, strict=True).eval()
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=model_dir,
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    validate_processors(pre, post, cfg)
    rename = training.get("rename_map", {})
    if not isinstance(rename, dict):
        raise ValueError("Invalid checkpoint rename_map")
    mixed_precision = training.get("accelerator", {}).get("mixed_precision", "no")
    # 本地数据缺失必须报错，不能为了评估自动下载或修改数据集。
    with (
        patch.object(
            LeRobotDatasetMetadata, "_pull_from_repo", side_effect=FileNotFoundError("Missing metadata")
        ),
        patch.object(LeRobotDataset, "_download", side_effect=FileNotFoundError("Missing local dataset")),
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
    windows = build_windows(meta.episodes, episodes, mapping, n_obs_steps=1, n_action_steps=cfg.chunk_size)
    metrics, predictions = evaluate_actions(
        policy,
        make_loader(
            Subset(dataset, [window["relative_index"] for window in windows]),
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        ),
        windows,
        meta.camera_keys,
        rename,
        pre,
        post,
        mixed_precision=mixed_precision,
    )
    result = {"action_errors": metrics}
    output.mkdir(parents=True)
    write_json(
        output / "manifest.json",
        {
            "checkpoint": str(model_dir),
            "checkpoint_file_sha256": {
                str(p.relative_to(model_dir)): file_hash(p)
                for p in sorted(model_dir.rglob("*"))
                if p.is_file()
            },
            "split_manifest_sha256": file_hash(split_path),
            "dataset_info_sha256": file_hash(root / "meta/info.json"),
            "dataset_conventions_sha256": file_hash(root / "meta/fastumi.json"),
            "dataset_root": str(root),
            "dataset_repo_id": repo_id,
            "eval_episodes": episodes,
            "windows": windows,
            "seeds": list(EVAL_SEEDS),
            "batch_size": batch_size,
            "chunk_size": cfg.chunk_size,
            "n_action_steps": cfg.n_action_steps,
            "num_steps": cfg.num_steps,
            "device": device,
            "mixed_precision": mixed_precision,
            "time_offsets": list(range(cfg.chunk_size)),
            "note": "Open-loop physical errors; not task success rate or training Flow Matching loss.",
        },
    )
    write_json(output / "results.json", result)
    write_json(output / "predictions.json", predictions)
    print(f"Evaluated {len(episodes)} episodes / {len(windows)} windows: {output}", flush=True)
    return result


def main() -> None:
    """命令行仅接受保存的本地checkpoint，新建输出目录以保留评估历史。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output_dir, args.device, args.num_workers, args.batch_size)


if __name__ == "__main__":
    main()
