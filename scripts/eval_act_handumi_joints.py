#!/usr/bin/env python
"""在 UMI 留出回合上评估 ACT 的 RM75B 绝对关节角预测。"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import Subset

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.export.package import load_policy, load_processors
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION
from lerobot.utils.umi_evaluation import (
    WINDOWS_PER_EPISODE,
    build_windows,
    ensure_local_metadata,
    make_loader,
    prepare_batch,
    read_json,
    resolve_checkpoint,
    validate_split,
)


@torch.inference_mode()
def evaluate(
    checkpoint: Path,
    device: str = "cuda:0",
    windows_per_episode: int = WINDOWS_PER_EPISODE,
    batch_size: int = 1,
) -> None:
    """读取检查点的留出划分，打印执行窗口与完整动作块的逐关节误差。"""
    if windows_per_episode < 1 or batch_size < 1:
        raise ValueError("每回合窗口数和批大小必须为正整数")

    model_dir, manifest_path = resolve_checkpoint(checkpoint)
    training = read_json(model_dir / "train_config.json")
    root, repo_id, episodes = validate_split(read_json(manifest_path), training)
    ensure_local_metadata(root)
    meta = LeRobotDatasetMetadata(repo_id, root=root)

    # 用关节名称校验标签语义，避免把同为七维的 TCP 动作当作关节角。
    joint_names = [f"joint{index}.pos" for index in range(1, 8)]
    action_meta = meta.features.get(ACTION, {})
    if (action_meta.get("names") or [])[:7] != joint_names:
        raise ValueError("动作的前 7 维必须按 joint1.pos 至 joint7.pos 排列，单位为弧度")

    policy = load_policy(model_dir, device)
    if not isinstance(policy, ACTPolicy):
        raise ValueError("检查点必须是 ACT 策略")
    cfg = policy.config
    action = cfg.action_feature
    if action is None or action.shape not in ((7,), (8,)) or action.shape != tuple(action_meta["shape"]):
        raise ValueError("模型与数据的动作维度必须一致，支持 7 个关节或额外 1 维右夹爪")
    pre, post = load_processors(model_dir, cfg, device)

    # 只读取保存的留出回合，按训练时的采样频率和视频后端取样。
    rename_map = training.get("rename_map", {})
    dataset = LeRobotDataset(
        repo_id,
        root=root,
        episodes=episodes,
        delta_timestamps=resolve_delta_timestamps(cfg, meta, rename_map=rename_map),
        video_backend=training["dataset"].get("video_backend"),
        return_uint8=True,
        tolerance_s=training.get("tolerance_s", 1e-4),
    )
    index_mapping = dataset.absolute_to_relative_idx
    if index_mapping is None:
        raise ValueError("留出数据缺少帧索引映射")
    windows = build_windows(
        meta.episodes,
        episodes,
        index_mapping,
        n_obs_steps=cfg.n_obs_steps,
        windows_per_episode=windows_per_episode,
        n_action_steps=cfg.chunk_size,
    )
    loader = make_loader(
        Subset(dataset, [window["relative_index"] for window in windows]),
        batch_size=batch_size,
        num_workers=0,
        device=device,
    )

    # 取出动作标签和补帧掩码，使用当前观测预测并在原始单位下计算误差。
    errors: list[torch.Tensor] = []
    for raw in loader:
        target = raw.pop(ACTION)
        if raw.pop("action_is_pad").any():
            raise ValueError("离线评估窗口不能包含动作补帧")
        batch = prepare_batch(raw, meta.camera_keys, rename_map, pre)
        prediction = post(policy.predict_action_chunk(batch)).cpu()
        if prediction.shape != target.shape:
            raise ValueError(f"预测形状 {prediction.shape} 与动作标签形状 {target.shape} 不一致")
        errors.append((prediction - target).abs())

    absolute_errors = torch.cat(errors)
    if not torch.isfinite(absolute_errors).all():
        raise ValueError("动作误差包含非有限值")

    print(f"评估 {len(episodes)} 个回合，{len(windows)} 个窗口")
    for label, horizon in (("执行窗口", cfg.n_action_steps), ("完整动作块", cfg.chunk_size)):
        values = absolute_errors[:, :horizon].flatten(0, 1)
        joint_errors = torch.rad2deg(values[:, :7])
        print(f"{label}（{horizon} 步）joint1–7 MAE（度）", joint_errors.mean(dim=0).tolist())
        print(f"{label}（{horizon} 步）joint1–7 P95（度）", joint_errors.quantile(0.95, dim=0).tolist())
        if values.shape[-1] == 8:
            print(f"{label}（{horizon} 步）右夹爪 MAE（归一化开度）", values[:, 7].mean().item())


def main() -> None:
    """解析本地检查点、推理设备和窗口采样参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="检查点目录或 pretrained_model 子目录")
    parser.add_argument("--device", default="cuda:0", help="推理设备，默认 cuda:0")
    parser.add_argument(
        "--windows-per-episode",
        type=int,
        default=WINDOWS_PER_EPISODE,
        help=f"每个留出回合选取的完整窗口数，默认 {WINDOWS_PER_EPISODE}",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="每批评估的窗口数，默认 1")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.device, args.windows_per_episode, args.batch_size)


if __name__ == "__main__":
    main()
