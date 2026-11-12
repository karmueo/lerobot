#!/usr/bin/env python

# Copyright 2024 Columbia Artificial Intelligence, Robotics Lab,
# and The HuggingFace Inc. team. All rights reserved.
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
from typing import Any

import torch

from lerobot.configs import PolicyFeature
from lerobot.processor import (
    AbsolutePoseProcessorStep,
    DiffusionObservationProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    RelativePoseProcessorStep,
    make_default_policy_processor_steps,
    make_default_pre_post_processors,
    make_policy_processor_pipelines,
)

from .configuration_diffusion import DiffusionConfig


def make_diffusion_pre_post_processors(
    config: DiffusionConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """
    Constructs pre-processor and post-processor pipelines for a diffusion policy.

    The pre-processing pipeline prepares the input data for the model by:
    1. Renaming features.
    2. Normalizing the input and output features based on dataset statistics.
    3. Adding a batch dimension.
    4. Moving the data to the specified device.

    The post-processing pipeline handles the model's output by:
    1. Moving the data to the CPU.
    2. Unnormalizing the output features to their original scale.

    Args:
        config: The configuration object for the diffusion policy,
            containing feature definitions, normalization mappings, and device information.
        dataset_stats: A dictionary of statistics used for normalization.
            Defaults to None.

    When ``config.use_relative_pose`` is enabled, an SE(3) relative-pose step is inserted before
    normalization and its inverse after unnormalization (UMI / FastUMI style):
    ``raw -> dual reference state / relative rotvec action -> normalize -> model -> unnormalize -> absolute pose``.
    The provided ``dataset_stats`` must then describe the relative space (see
    ``compute_relative_pose_stats``).

    Returns:
        A tuple containing the configured pre-processor and post-processor pipelines.
    """
    needs_observation_step = config.serial_observation or (
        config.resize_mode == "letterbox" and config.resize_shape is not None
    )
    if not config.use_relative_pose and not needs_observation_step:
        return make_default_pre_post_processors(config, dataset_stats)

    # 归一化作用于模型内部布局，外部原始特征仍保持七维。
    if config.use_relative_pose and dataset_stats is not None:
        for key, width in (
            ("observation.state", config.model_state_dim),
            ("action", config.model_action_dim),
        ):
            for name, value in dataset_stats.get(key, {}).items():
                if name != "count" and torch.as_tensor(value).numel() != width:
                    raise ValueError(
                        "相对位姿统计量不匹配：旧 10 维格式不再支持，请重新训练 (state=14, action=7)"
                    )
    steps = make_default_policy_processor_steps(config, dataset_stats)
    if config.use_relative_pose:
        steps.normalize.features = dict(steps.normalize.features)
        state_feature = config.robot_state_feature
        if state_feature is None:
            raise ValueError("双参考系模式需要 observation.state")
        steps.normalize.features["observation.state"] = PolicyFeature(
            state_feature.type, (config.model_state_dim,)
        )
    # 先在输入所在设备缩图，避免单帧部署输入为 CPU 原图时将 1080p 历史整体搬入 GPU。
    input_steps: list[ProcessorStep] = [steps.rename_observations, steps.add_batch_dim]
    if needs_observation_step:
        input_steps.append(
            DiffusionObservationProcessorStep(
                image_keys=list(config.image_features),
                resize_shape=config.resize_shape if config.resize_mode == "letterbox" else None,
                serial_observation=config.serial_observation,
                n_obs_steps=config.n_obs_steps,
            )
        )
    input_steps.append(steps.to_device)
    if not config.use_relative_pose:
        input_steps.append(steps.normalize)
        return make_policy_processor_pipelines(
            input_steps=input_steps, output_steps=[steps.unnormalize, steps.to_cpu]
        )
    relative_step = RelativePoseProcessorStep(
        enabled=True,
        state_pose_starts=list(config.relative_pose_state_starts),
        action_pose_starts=config.relative_pose_action_starts,
        n_obs_steps=config.n_obs_steps,
        serial_observation=config.serial_observation,
    )
    absolute_step = AbsolutePoseProcessorStep(
        enabled=True,
        state_pose_starts=list(config.relative_pose_state_starts),
        action_pose_starts=config.relative_pose_action_starts,
        relative_step=relative_step,
    )
    # 相对转换必须在设备迁移之后（与归一化同设备）、归一化之前；绝对还原在反归一化之后
    input_steps.extend([relative_step, steps.normalize])
    output_steps: list[ProcessorStep] = [steps.unnormalize, absolute_step, steps.to_cpu]
    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)
