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
"""根据训练 YAML 与检查点，将 RM75B 实机观测适配为单臂 Diffusion 输入。

默认读取 outputs/deploy/rm75b，向独立目录写入每次请求的 JSON 和汇总清单。
observation.state 是归一化前的 [T, 7 或 14]；归一化统计量来自必传检查点。
保留 inference_inputs 目录并复制原图及附件；图像路径相对当前 observation.json。
按时序在 model_inputs 中生成 T 个独立图片文件，不对原图进行缩放或重新编码。
target.txt 原样复制，保持 base 坐标系 XYZ；未执行图像裁剪、缩放或归一化。
非串行模式缺失历史时重复最早帧补齐；--require-history 可禁止这种补齐。
串行模式按配置重复当前图片与完整状态。转换结果不能再次送入完整 policy_preprocessor。

用法：
    uv run python scripts/convert_rm75b_observations.py \
        --config-path scripts/config/umi/dp_handumi_tcp_dual_reference_train.yaml \
        --checkpoint outputs/train/EXPERIMENT/checkpoints/last/pretrained_model \
        --input outputs/deploy/rm75b --output outputs/deploy/rm75b_config_adapted

开启相对位姿时每帧为 [episode_xyz, episode_rotvec, gripper, current_xyz, current_rotvec, gripper]；
关闭时仅保留前七维。
目标的 episode_start_tcp 与 current_tcp 字段分别使用同一回合锚点和本次请求末帧 TCP。
目标只有位置，不能构成完整七维动作；目标也不是该检查点的输入特征。
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import cv2
import draccus
import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from safetensors.torch import load_file

from lerobot.configs.types import NormalizationMode
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.processor.converters import create_transition, transition_to_observation
from lerobot.processor.normalize_processor import NormalizerProcessorStep
from lerobot.processor.relative_pose_processor import (
    axis_angle_to_matrix,
    dual_reference_state,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
POSE_NAMES = ["x", "y", "z", "rx", "ry", "rz", "gripper"]


def read_json(path: Path) -> dict[str, Any]:
    """读取本地 UTF-8 JSON，不访问 Hub。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    """写入有限数值的 JSON，禁止静默覆盖已有转换结果。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_target(path: Path) -> NDArray[np.float64]:
    """读取 x=..., y=..., z=... 格式；位置单位与实机日志一致，均为米。"""
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    match = re.fullmatch(
        rf"\s*x\s*=\s*({number})\s*,\s*y\s*=\s*({number})\s*,\s*z\s*=\s*({number})\s*",
        path.read_text(encoding="utf-8"),
    )
    if match is None:
        raise ValueError(f"{path}: expected x=..., y=..., z=... in meters")
    target = np.asarray(match.groups(), dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError(f"{path}: target must be finite")
    return target


def rigid_transform(value: Any, name: str) -> NDArray[np.float64]:
    """检查 base_from_tcp 齐次矩阵，防止把逆变换或非旋转矩阵用于坐标转换。"""
    transform = np.asarray(value, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{name}: expected finite 4x4 transform")
    rotation = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
    ):
        raise ValueError(f"{name}: invalid rigid transform")
    return transform


def point_in_tcp(point: NDArray[np.float64], base_from_tcp: NDArray[np.float64]) -> list[float]:
    """用 Rᵀ(p_base - t) 将 base 下目标点转换为 TCP 下位置。"""
    return (base_from_tcp[:3, :3].T @ (point - base_from_tcp[:3, 3])).tolist()


def decode_policy(value: Any, name: str) -> ACTConfig | DiffusionConfig:
    """复用训练配置类补全默认值；配置解析固定在 CPU，不加载网络权重。"""
    if not isinstance(value, dict) or value.get("type") not in ("diffusion", "act"):
        raise ValueError(f"{name}: only diffusion and act policies are supported")
    options = {key: item for key, item in value.items() if key != "type"}
    options["device"] = "cpu"
    if "n_obs_steps" in options and type(options["n_obs_steps"]) is not int:
        raise ValueError(f"{name}: n_obs_steps must be a positive integer")
    policy = (
        draccus.decode(ACTConfig, options)
        if value["type"] == "act"
        else draccus.decode(DiffusionConfig, options)
    )
    if type(policy.n_obs_steps) is not int or policy.n_obs_steps < 1:
        raise ValueError(f"{name}: n_obs_steps must be a positive integer")
    if (
        isinstance(policy, DiffusionConfig)
        and policy.use_relative_pose
        and (policy.relative_pose_state_starts != [0] or policy.resolved_relative_pose_action_starts != [0])
    ):
        raise ValueError(f"{name}: only one pose group starting at zero is supported")
    return policy


def load_preprocessing(
    checkpoint: Path, config_path: Path
) -> tuple[ACTConfig | DiffusionConfig, NormalizerProcessorStep]:
    """校验 YAML、检查点与处理器的一致性，仅恢复 CPU 状态归一化器。"""
    training = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(training, dict):
        raise ValueError("Training YAML must contain a policy mapping")
    saved_value = read_json(checkpoint / "config.json")
    if isinstance(training.get("policy"), dict) and training["policy"].get("type") != saved_value.get("type"):
        raise ValueError("Training YAML and checkpoint disagree on policy type")
    policy = decode_policy(training.get("policy"), str(config_path))
    saved = decode_policy(saved_value, str(checkpoint))
    if type(policy) is not type(saved):
        raise ValueError("Training YAML and checkpoint disagree on policy type")
    # ACT 仅检查原生单帧观测；DP 保留原有历史、相对处理和缩放校验。
    fields = (
        ("n_obs_steps", "normalization_mapping", "chunk_size", "n_action_steps")
        if isinstance(policy, ACTConfig)
        else (
            "n_obs_steps",
            "serial_observation",
            "use_relative_pose",
            "relative_pose_state_starts",
            "resolved_relative_pose_action_starts",
            "normalization_mapping",
            "resize_shape",
            "resize_mode",
            "crop_ratio",
            "crop_shape",
        )
    )
    for field in fields:
        if getattr(policy, field) != getattr(saved, field):
            raise ValueError(f"Training YAML and checkpoint disagree on {field}")
    if policy.input_features and policy.input_features != saved.input_features:
        raise ValueError("Training YAML and checkpoint disagree on input_features")
    state_feature = saved.robot_state_feature
    if state_feature is None or tuple(state_feature.shape) != (7,) or len(saved.image_features) != 1:
        raise ValueError("Expected single-arm seven-dimensional states and a single camera")
    if saved.input_features is None or len(saved.input_features) != 2:
        raise ValueError("Only state and a single camera are supported as input features")
    saved.validate_features()
    width = 14 if isinstance(policy, DiffusionConfig) and policy.use_relative_pose else 7
    steps = read_json(checkpoint / "policy_preprocessor.json")["steps"]
    observation_steps = [
        step["config"] for step in steps if step["registry_name"] == "diffusion_observation_processor"
    ]
    needs_observation_step = isinstance(policy, DiffusionConfig) and (
        policy.serial_observation or (policy.resize_mode == "letterbox" and policy.resize_shape is not None)
    )
    if len(observation_steps) != int(needs_observation_step):
        raise ValueError("Checkpoint diffusion_observation_processor does not match policy configuration")
    if observation_steps and isinstance(policy, DiffusionConfig):
        observation_step = observation_steps[0]
        expected_resize = policy.resize_shape if policy.resize_mode == "letterbox" else None
        if (
            observation_step.get("n_obs_steps") != policy.n_obs_steps
            or observation_step.get("serial_observation", False) != policy.serial_observation
            or observation_step.get("resize_shape") != (list(expected_resize) if expected_resize else None)
            or observation_step.get("image_keys") != list(saved.image_features)
        ):
            raise ValueError("Checkpoint diffusion_observation_processor settings disagree with policy")
    relatives = [step["config"] for step in steps if step["registry_name"] == "relative_pose_processor"]
    if isinstance(policy, DiffusionConfig) and policy.use_relative_pose:
        if len(relatives) != 1:
            raise ValueError("Expected one format-v2 relative_pose_processor")
        relative = relatives[0]
        expected = {
            "format_version": 2,
            "enabled": True,
            "state_pose_starts": [0],
            "n_obs_steps": policy.n_obs_steps,
            "serial_observation": policy.serial_observation,
        }
        for key, value in expected.items():
            if relative.get(key, False if key == "serial_observation" else None) != value:
                raise ValueError(f"Checkpoint relative_pose_processor disagrees on {key}")
        if relative.get("action_pose_starts") not in (None, [0]):
            raise ValueError("Unsupported action pose layout in checkpoint processor")
    elif any(relative.get("enabled") for relative in relatives):
        raise ValueError("Checkpoint unexpectedly enables relative_pose_processor")
    normalizers = [step for step in steps if step["registry_name"] == "normalizer_processor"]
    if len(normalizers) != 1:
        raise ValueError("Expected one saved normalizer_processor")
    normalizer = normalizers[0]
    normalizer_config = normalizer["config"]
    if normalizer_config["features"].get("observation.state") != {"type": "STATE", "shape": [width]}:
        raise ValueError(f"Expected {width}-dimensional STATE feature in saved normalizer")
    for feature in saved.input_features.values():
        kind = feature.type.value
        if normalizer_config["norm_map"].get(kind) != policy.normalization_mapping.get(kind):
            raise ValueError(f"Checkpoint normalizer disagrees on {kind} normalization")
    observation_keys = normalizer_config.get("normalize_observation_keys")
    if observation_keys is not None and "observation.state" not in observation_keys:
        raise ValueError("Checkpoint normalizer excludes observation.state")
    state_file = normalizer["state_file"]
    if Path(state_file).name != state_file:
        raise ValueError("Normalizer state_file must be inside the checkpoint directory")
    state = load_file(checkpoint / state_file, device="cpu")
    required = {
        NormalizationMode.IDENTITY: (),
        NormalizationMode.MIN_MAX: ("min", "max"),
        NormalizationMode.MEAN_STD: ("mean", "std"),
        NormalizationMode.QUANTILES: ("q01", "q99"),
        NormalizationMode.QUANTILE10: ("q10", "q90"),
    }[policy.normalization_mapping["STATE"]]
    for key in required:
        tensor = state.get(f"observation.state.{key}")
        if tensor is None or tensor.shape != (width,) or not torch.isfinite(tensor).all():
            raise ValueError(f"Expected finite {width}-dimensional observation.state.{key} statistics")
    processor = NormalizerProcessorStep(**normalizer_config, device="cpu")
    processor.load_state_dict(state)
    if isinstance(policy, ACTConfig):
        if saved.action_feature is None or saved.action_feature.shape != (7,):
            raise ValueError("Expected seven-dimensional ACT actions")
        policy.input_features = saved.input_features
        policy.output_features = saved.output_features
    return policy, processor


def act_image_preprocessing(config_path: Path, policy: ACTConfig) -> dict[str, Any]:
    """从训练数据元信息恢复外部图像处理，防止凭模型类型猜测缩放方法。"""
    training = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path(training["dataset"]["root"]).expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    metadata = read_json(root / "meta/fastumi.json")
    size = metadata.get("image_size")
    if metadata.get("image_preprocessing") != "center_crop_inter_area":
        raise ValueError("ACT RM75B input requires center_crop_inter_area training metadata")
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("Invalid training image_size")
    if len(policy.image_features) != 1 or tuple(
        next(iter(policy.image_features.values())).shape[-2:]
    ) != tuple(size):
        raise ValueError("Training image_size disagrees with ACT checkpoint")
    return {"method": "center_crop_inter_area", "image_size": size}


def center_crop_area(image: NDArray[np.uint8], size: tuple[int, int]) -> NDArray[np.uint8]:
    """匹配 FastUMI 的 round、居中整除及 INTER_AREA；size 顺序为高、宽。"""
    height, width = image.shape[:2]
    target_h, target_w = size
    if min(height, width, target_h, target_w) <= 0:
        raise ValueError("Image dimensions must be positive")
    ratio = target_w / target_h
    crop_h, crop_w = height, width
    if width / height > ratio:
        crop_w = min(width, round(height * ratio))
    else:
        crop_h = min(height, round(width / ratio))
    y, x = (height - crop_h) // 2, (width - crop_w) // 2
    return cv2.resize(
        image[y : y + crop_h, x : x + crop_w], (target_w, target_h), interpolation=cv2.INTER_AREA
    )


def convert_observation(
    source: Path,
    target_base: NDArray[np.float64],
    policy: ACTConfig | DiffusionConfig | SmolVLAConfig,
    normalizer: NormalizerProcessorStep,
    *,
    require_history: bool = False,
) -> dict[str, Any]:
    """转换单次请求；复用训练的 SE(3) 拼接，保留历史缺失标记及原始图像引用。"""
    raw = read_json(source)
    if (source.parent / "model_inputs").exists():
        raise FileExistsError(f"{source}: model_inputs is reserved for generated input frames")
    anchor = rigid_transform(raw["anchor"], "anchor")
    capture = rigid_transform(raw["capture_tcp"], "capture_tcp")
    states = np.asarray(raw["states"], dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 7 or len(states) < 1:
        raise ValueError(f"{source}: expected non-empty rows of seven-dimensional states")
    if not np.isfinite(states).all() or ((states[:, 6] < 0) | (states[:, 6] > 1)).any():
        raise ValueError(f"{source}: non-finite state or gripper outside [0, 1]")
    count = len(states)
    for key in ("timestamps", "frame_ids", "images"):
        if len(raw[key]) != count:
            raise ValueError(f"{source}: {key} and states have different lengths")
    if not np.isfinite(raw["timestamps"]).all() or np.any(np.diff(raw["timestamps"]) <= 0):
        raise ValueError(f"{source}: timestamps must be finite and strictly increasing")
    # 旧日志虽标记 current_tcp，保存的 states 实际仍相对 anchor；与 base 实测矩阵交叉核验。
    expected_position = anchor[:3, :3].T @ (capture[:3, 3] - anchor[:3, 3])
    expected_rotation = anchor[:3, :3].T @ capture[:3, :3]
    actual_rotation = axis_angle_to_matrix(torch.from_numpy(states[-1, 3:6])).numpy()
    if not np.allclose(states[-1, :3], expected_position, atol=1e-5) or not np.allclose(
        actual_rotation, expected_rotation, atol=1e-5
    ):
        raise ValueError(f"{source}: states are not expressed in the saved episode anchor frame")
    n_obs_steps = policy.n_obs_steps
    serial = isinstance(policy, DiffusionConfig) and policy.serial_observation
    padding = 0 if serial else max(n_obs_steps - count, 0)
    if padding and require_history:
        raise ValueError(f"{source}: missing real history ({count}/{n_obs_steps} frames)")
    # 单次请求内部取最近 N 帧；串行模式始终重复当前帧，不使用其他请求补历史。
    indices = (
        [count - 1] * n_obs_steps
        if serial
        else [0] * padding + list(range(max(count - n_obs_steps, 0), count))
    )
    history = torch.from_numpy(states[indices]).float()
    model_state = history.unsqueeze(0)
    if isinstance(policy, DiffusionConfig) and policy.use_relative_pose:
        identity_frames = list(range(n_obs_steps)) if serial else [-1]
        model_state = dual_reference_state(model_state, [0], identity_frames)
    processed = normalizer(create_transition(observation={"observation.state": model_state}))
    normalized = transition_to_observation(processed)["observation.state"]
    if not torch.isfinite(normalized).all():
        raise ValueError(f"{source}: normalized states are not finite")
    images = [(source.parent / name).resolve(strict=True) for name in raw["images"]]
    if any(not image.is_file() for image in images):
        raise ValueError(f"{source}: each image must reference a file")
    image_sources = [Path(os.path.relpath(images[index], source.parent)).as_posix() for index in indices]
    image_paths = [f"model_inputs/{slot:02d}{images[index].suffix}" for slot, index in enumerate(indices)]
    # 同时保留 base 姿态，便于验证目标坐标的往返转换；目标只有 XYZ，不构造虚假的七维动作。
    return {
        "source": str(source),
        "episode_id": raw["episode_id"],
        "request_id": raw["request_id"],
        "history": {
            "available_frames": count,
            "padded_frames": padding,
            "repeated_frames": n_obs_steps - 1 if serial else padding,
            "padding": "repeat_current" if serial else "repeat_first",
            "source_indices": indices,
            "time_offsets": list(range(1 - n_obs_steps, 1)),
        },
        "timestamps": [raw["timestamps"][index] for index in indices],
        "frame_ids": [raw["frame_ids"][index] for index in indices],
        "images": image_paths,
        "image_sources": image_sources,
        "observation.state.episode_start_tcp": history.tolist(),
        "observation.state": model_state[0].tolist(),
        "observation.state.normalized": normalized[0].tolist(),
        "target.position.base": target_base.tolist(),
        "target.position.episode_start_tcp": point_in_tcp(target_base, anchor),
        "target.position.current_tcp": point_in_tcp(target_base, capture),
        "base_from_episode_start_tcp": anchor.tolist(),
        "base_from_current_tcp": capture.tolist(),
    }


def convert_runs(
    source: Path, output: Path, checkpoint: Path, *, config_path: Path, require_history: bool = False
) -> dict[str, Any]:
    """递归转换带 target.txt 的运行目录；先完成验证，再写入独立目录。"""
    source, output, checkpoint = (path.expanduser().resolve() for path in (source, output, checkpoint))
    if not source.is_dir():
        raise NotADirectoryError(source)
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Input and output directories must not contain one another")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; choose a new --output directory")
    config_path = config_path.expanduser().resolve(strict=True)
    policy, normalizer = load_preprocessing(checkpoint, config_path)
    image_spec = act_image_preprocessing(config_path, policy) if isinstance(policy, ACTConfig) else None
    runs = sorted(path.parent for path in source.rglob("target.txt"))
    if not runs:
        raise FileNotFoundError(f"No target.txt found below {source}")
    records: list[tuple[Path, dict[str, Any]]] = []
    converted_sources: set[Path] = set()
    for run in runs:
        target = read_target(run / "target.txt")
        observations = sorted((run / "inference_inputs").glob("*/observation.json"))
        if not observations:
            raise FileNotFoundError(f"{run}: no inference_inputs/*/observation.json")
        anchors: dict[int, Any] = {}
        for observation in observations:
            record = convert_observation(
                observation, target, policy, normalizer, require_history=require_history
            )
            if image_spec is not None:
                record["image_preprocessing"] = image_spec
            episode = record["episode_id"]
            anchor = record["base_from_episode_start_tcp"]
            if episode in anchors and not np.allclose(anchors[episode], anchor, atol=1e-8):
                raise ValueError(f"{observation}: anchor changed within episode {episode}")
            anchors[episode] = anchor
            # 输出保留完整相对目录，图像必须位于会一起复制的 inference_inputs 内。
            for image in record["image_sources"]:
                image_source = (observation.parent / image).resolve(strict=True)
                if not image_source.is_relative_to(run / "inference_inputs"):
                    raise ValueError(f"{observation}: image is outside inference_inputs: {image}")
            destination = observation.relative_to(source)
            records.append((destination, record))
            converted_sources.add(observation)
    summary = {
        "source": str(source),
        "checkpoint": str(checkpoint),
        "config_path": str(config_path),
        "effective_policy": {
            "type": policy.type,
            "n_obs_steps": policy.n_obs_steps,
            **(
                {"chunk_size": policy.chunk_size, "n_action_steps": policy.n_action_steps}
                if isinstance(policy, ACTConfig)
                else {}
            ),
            "serial_observation": getattr(policy, "serial_observation", False),
            "use_relative_pose": getattr(policy, "use_relative_pose", False),
            "relative_pose_state_starts": getattr(policy, "relative_pose_state_starts", [0]),
            "relative_pose_action_starts": getattr(policy, "resolved_relative_pose_action_starts", [0]),
            "normalization_mapping": policy.normalization_mapping,
            "resize_shape": getattr(policy, "resize_shape", None),
            "resize_mode": getattr(policy, "resize_mode", None),
            "crop_ratio": getattr(policy, "crop_ratio", None),
            "crop_shape": getattr(policy, "crop_shape", None),
        },
        **({"image_preprocessing": image_spec} if image_spec else {}),
        "runs": len(runs),
        "observations": len(records),
        "padded_observations": sum(record["history"]["padded_frames"] > 0 for _, record in records),
        "repeated_observations": sum(record["history"]["repeated_frames"] > 0 for _, record in records),
        "state_shape": [policy.n_obs_steps, 14 if getattr(policy, "use_relative_pose", False) else 7],
        "state_names": [
            f"{frame}.{name}"
            for frame in (
                ("episode_start_tcp", "current_tcp")
                if getattr(policy, "use_relative_pose", False)
                else ("episode_start_tcp",)
            )
            for name in POSE_NAMES
        ],
        "position_unit": "m",
        "rotation": "rotation_vector_rad",
        "target_note": "XYZ only; orientation and gripper are unknown. Target is not a policy input feature.",
        "image_note": "Original images and attachments are preserved; each time slot has an independent copy in model_inputs. Image paths are relative to observation.json. Crop, resize and image normalization are not applied.",
        "target_file_note": "target.txt is copied unchanged and contains XYZ in the robot base frame.",
        "usage": "State layout and normalization are already applied; do not apply the full policy_preprocessor again. time_offsets label temporal slots, not additional captures.",
        "files": [str(path) for path, _ in records],
    }

    def skip_converted_observations(directory: str, names: list[str]) -> set[str]:
        """复制附件时跳过待转换 JSON，保留 write_json 禁止覆盖的约束。"""
        return {name for name in names if Path(directory) / name in converted_sources}

    # 所有观测验证通过后才复制；保留空目录和附件，目标文本按原始字节复制。
    for run in runs:
        destination_run = output / run.relative_to(source)
        shutil.copytree(
            run / "inference_inputs",
            destination_run / "inference_inputs",
            ignore=skip_converted_observations,
        )
        shutil.copy2(run / "target.txt", destination_run / "target.txt")
    for path, record in records:
        # 各时序槽单独复制，即使源帧相同也生成不同文件；保留源编码和尺寸。
        for image_source, image_target in zip(record["image_sources"], record["images"], strict=True):
            destination_image = output / path.parent / image_target
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(record["source"]).parent / image_source, destination_image)
        write_json(output / path, record)
    write_json(output / "conversion.json", summary)
    return summary


def main() -> None:
    """解析输入、输出与检查点路径，并报告单帧补齐数量。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "outputs/deploy/rm75b")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/deploy/rm75b_config_adapted")
    parser.add_argument("--config-path", type=Path, required=True, help="模型训练 YAML 配置")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="包含配置和归一化统计量的 pretrained_model"
    )
    parser.add_argument("--require-history", action="store_true", help="非串行模式缺少真实历史帧时直接报错")
    args = parser.parse_args()
    summary = convert_runs(
        args.input,
        args.output,
        args.checkpoint,
        config_path=args.config_path,
        require_history=args.require_history,
    )
    print(
        json.dumps(
            {key: summary[key] for key in ("runs", "observations", "state_shape", "padded_observations")}
        )
    )
    print(f"Output: {args.output.resolve()}")
    if summary["padded_observations"]:
        print("注意：缺失历史的样本已复制首帧补齐；这不等同于训练使用的真实两帧历史。")


if __name__ == "__main__":
    main()
