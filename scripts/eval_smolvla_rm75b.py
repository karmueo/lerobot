#!/usr/bin/env python
"""训练结束后，用原始RM75B观测复核SmolVLA到target的开环距离。"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import NormalizerProcessorStep
from lerobot.utils.random_utils import seeded_context

from .convert_rm75b_observations import convert_observation, read_target
from .eval_rm75b_observations import positions_in_base, write_plots
from .eval_smolvla_handumi_tcp import validate_processors


def read_json(path: Path) -> Any:
    """读取本地产物，不访问远端或写回数据集。"""
    return json.loads(path.read_text(encoding="utf-8"))


def distance_summary(values: list[float]) -> dict[str, float]:
    """保留全部种子的均值与范围，不用最佳采样代替稳定效果。"""
    if not values or not np.isfinite(values).all():
        raise ValueError("Empty or non-finite distances")
    return {"mean_m": float(np.mean(values)), "min_m": min(values), "max_m": max(values)}


def format_distance(metric: dict[str, float]) -> str:
    """将米转厘米，同时展示多种子范围。"""
    return f"{metric['mean_m'] * 100:.2f} ({metric['min_m'] * 100:.2f}–{metric['max_m'] * 100:.2f})"


@torch.inference_mode()
def evaluate(checkpoint: Path, source: Path, output: Path) -> dict[str, Any]:
    """每请求仅使用最后一帧真实图像和状态，预测完整块后同时评估10/50步。"""
    if output.exists():
        raise FileExistsError(output)
    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if not isinstance(cfg, SmolVLAConfig) or cfg.n_obs_steps != 1 or len(cfg.image_features) != 1:
        raise ValueError("Expected single-camera single-observation SmolVLA")
    if cfg.action_feature is None or cfg.action_feature.shape != (7,) or not cfg.use_cache:
        raise ValueError("Expected seven-dimensional cached SmolVLA")
    training = read_json(checkpoint / "train_config.json")
    conventions = read_json(Path(training["dataset"]["root"]) / "meta/fastumi.json")
    if any(
        conventions.get(key) != value
        for key, value in {
            "pose_frame": "episode_start_tcp",
            "image_preprocessing": "none",
            "position_unit": "m",
            "rotation_unit": "rad",
            "action_layout": "xyz_rotvec_gripper",
        }.items()
    ):
        raise ValueError("Expected native images and episode-start TCP dataset")
    cfg.device = "cuda:0"
    policy = SmolVLAPolicy.from_pretrained(checkpoint, config=cfg, local_files_only=True, strict=True).eval()
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": cfg.device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    validate_processors(pre, post, cfg)
    normalizer = next(step for step in pre.steps if isinstance(step, NormalizerProcessorStep))
    camera = next(iter(cfg.image_features))
    seeds = (1000, 1001, 1002)
    runs = []
    output.mkdir(parents=True)
    for target_path in sorted(source.rglob("target.txt")):
        target = read_target(target_path)
        paths = sorted((target_path.parent / "inference_inputs").glob("*/observation.json"))
        if not paths:
            raise ValueError(f"No observations: {target_path}")
        paths.sort(key=lambda path: (read_json(path)["episode_id"], read_json(path)["request_id"]))
        predictions = []
        for path in paths:
            # 复用已验证的anchor/capture/state一致性检查；不生成或覆盖任何适配输入文件。
            record = convert_observation(path, target, cfg, normalizer, require_history=True)
            image_path = (path.parent / record["image_sources"][-1]).resolve(strict=True)
            if not image_path.is_relative_to(target_path.parent.resolve()):
                raise ValueError("Image outside original run")
            with Image.open(image_path) as image:
                rgb = pil_to_tensor(image.convert("RGB")).float() / 255
            raw = {
                "observation.state": torch.tensor(record["observation.state.episode_start_tcp"][-1]).float()[
                    None
                ],
                camera: rgb[None],
                "task": ["Pick and place"],
            }
            for seed in seeds:
                policy.reset()
                pre.reset()
                post.reset()
                with seeded_context(seed), torch.autocast("cuda", dtype=torch.bfloat16):
                    actual = post(policy.predict_action_chunk(pre(raw)))[0].float().cpu()
                if actual.shape != (cfg.chunk_size, 7):
                    raise ValueError("Unexpected action shape")
                xyz = positions_in_base(actual, record["base_from_episode_start_tcp"])
                distances = np.linalg.norm(xyz - target, axis=1)
                predictions.append(
                    {
                        "episode_id": record["episode_id"],
                        "request_id": record["request_id"],
                        "seed": seed,
                        "source": str(path),
                        "time_offsets": list(range(cfg.chunk_size)),
                        "current_base_m": np.asarray(record["base_from_current_tcp"])[:3, 3].tolist(),
                        "tcp_base_m": xyz.tolist(),
                        "actions_episode_start_tcp": actual.tolist(),
                        "target_distance_m": distances.tolist(),
                        "executed_endpoint_m": float(distances[cfg.n_action_steps - 1]),
                        "full_endpoint_m": float(distances[-1]),
                        "executed_min_m": float(distances[: cfg.n_action_steps].min()),
                        "full_min_m": float(distances.min()),
                    }
                )
        # 按episode/request时序取末次观测；同时保留每个episode的末次请求，避免混淆试验次数。
        identities = [(p["episode_id"], p["request_id"]) for p in predictions]
        last = max(identities)
        final = [p for p in predictions if (p["episode_id"], p["request_id"]) == last]
        per_episode = {}
        for episode in sorted({p["episode_id"] for p in predictions}):
            end = max(p["request_id"] for p in predictions if p["episode_id"] == episode)
            selected = [p for p in predictions if p["episode_id"] == episode and p["request_id"] == end]
            per_episode[str(episode)] = {
                "request_id": end,
                **{
                    key: distance_summary([p[key] for p in selected])
                    for key in ("executed_endpoint_m", "full_endpoint_m")
                },
            }
        result = {
            "run": target_path.parent.relative_to(source).as_posix(),
            "observations": len(paths),
            "target_base_m": target.tolist(),
            "last_observation": list(last),
            "last_observation_distances": {
                key: distance_summary([p[key] for p in final])
                for key in ("executed_endpoint_m", "full_endpoint_m", "executed_min_m", "full_min_m")
            },
            "closest_across_all_predictions_m": min(p["full_min_m"] for p in predictions),
            "per_episode_final": per_episode,
            "observed_final_distance_m": float(
                np.linalg.norm(np.asarray(final[0]["current_base_m"]) - target)
            ),
        }
        runs.append(result)
        for seed in seeds:
            write_plots(
                {
                    "run": result["run"],
                    "target_base_m": target.tolist(),
                    "predictions": [p for p in predictions if p["seed"] == seed],
                },
                output / result["run"] / f"seed_{seed}",
            )
        (output / result["run"] / "predictions.json").write_text(
            json.dumps(predictions, indent=2, allow_nan=False)
        )
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if len(runs) != 3:
        raise ValueError(f"Expected exactly three test runs, got {len(runs)}")
    report = {
        "checkpoint": str(checkpoint),
        "seeds": list(seeds),
        "position_unit": "m",
        "coordinate_frame": "robot_base",
        "n_action_steps": cfg.n_action_steps,
        "chunk_size": cfg.chunk_size,
        "runs": runs,
        "note": "Recorded observations only; predicted endpoints are not closed-loop task outcomes.",
    }
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return report


def main() -> None:
    """可等待正式训练完整结束，随后分别评估best/last并生成三组测试分析。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=Path("outputs/deploy/rm75b"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wait-log", type=Path)
    args = parser.parse_args()
    if args.wait_log:
        deadline = time.monotonic() + 6 * 3600
        while True:
            text = args.wait_log.read_text()
            if "End of training" in text:
                break
            if "Traceback (most recent call last)" in text:
                raise RuntimeError("Training failed; refusing to test an incomplete checkpoint")
            if time.monotonic() > deadline:
                raise TimeoutError("Training has not finished within six hours")
            time.sleep(30)
    # 步数写入成功不等于程序完整结束；同时检查最终训练状态，拒绝把中途模型当最终结果。
    state = read_json(args.train_dir / "checkpoints/last/training_state/training_step.json")
    if state["step"] != 60000:
        raise ValueError(f"Training incomplete: {state['step']}/60000")
    reports = {}
    for kind in ("best", "last"):
        checkpoint = (args.train_dir / f"checkpoints/{kind}/pretrained_model").resolve(strict=True)
        reports[kind] = evaluate(checkpoint, args.input.resolve(strict=True), args.output_dir / kind)
    lines = [
        "# SmolVLA 实机记录离线推理",
        "",
        "距离单位：cm；三种子均值及范围。",
        "",
        "| checkpoint | 测试组 | 末次观测前10步末点 | 末次观测50步末点 | 全记录最近预测点 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for kind, report in reports.items():
        for run in report["runs"]:
            lines.append(
                f"| {kind} | {run['run']} | {format_distance(run['last_observation_distances']['executed_endpoint_m'])} | {format_distance(run['last_observation_distances']['full_endpoint_m'])} | {run['closest_across_all_predictions_m'] * 100:.2f} |"
            )
    lines.extend(
        [
            "",
            "末点为固定已录观测下的预测，不能解释为闭环最终落点。全记录最近点从全部请求和种子中取最小值，属于乐观诊断。",
            "每回合末次请求、多种子详情及实际记录末端距离见对应 summary.json；三维轨迹见各组 seed_*/tcp_predictions.html。",
        ]
    )
    (args.output_dir / "analysis.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
