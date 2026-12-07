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

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching


@pytest.mark.parametrize("resize", [(4, 4), None])
def test_prepare_images_normalizes_uint8_inputs_before_resizing(resize):
    policy = SimpleNamespace(
        config=SimpleNamespace(
            image_features={"observation.images.camera": object()},
            resize_imgs_with_padding=resize,
            empty_cameras=0,
        )
    )
    image = torch.tensor([[[[0, 255], [128, 64]]]], dtype=torch.uint8).repeat(1, 3, 1, 1)

    images, image_masks = SmolVLAPolicy.prepare_images(policy, {"observation.images.camera": image})

    assert images[0].dtype == torch.float32
    assert images[0].min() >= -1.0
    assert images[0].max() <= 1.0
    assert image_masks[0].tolist() == [True]
    if resize is None:
        torch.testing.assert_close(images[0], image.float() / 255.0 * 2.0 - 1.0)


def test_denoising_preserves_self_and_cross_attention_prefix_cache() -> None:
    """真实DynamicCache在连续去噪时保留交叉前缀，并删除自注意力新增的suffix。"""
    transformers = pytest.importorskip("transformers")
    cache = transformers.DynamicCache()
    prefix = torch.randn(2, 1, 5, 4)
    for layer in (0, 1):
        cache.update(prefix.clone(), prefix.clone(), layer)
    actions = torch.randn(2, 3, 4)
    padding = torch.ones(2, 3, dtype=torch.bool)

    def forward(
        *, past_key_values: Any, inputs_embeds: list[torch.Tensor | None], **kwargs: Any
    ) -> tuple[list[torch.Tensor | None], Any]:
        """模拟交替层：self追加suffix，而cross只读取已缓存的固定prefix。"""
        assert inputs_embeds[1] is not None
        suffix = inputs_embeds[1].unsqueeze(1)
        past_key_values.update(suffix, suffix, 0)
        return [None, inputs_embeds[1]], past_key_values

    model = SimpleNamespace(
        config=SimpleNamespace(chunk_size=3, use_cache=True),
        embed_suffix=lambda value, timestep: (value, padding, padding),
        vlm_with_expert=SimpleNamespace(forward=forward),
        action_out_proj=torch.nn.Identity(),
    )
    for _ in range(3):
        output = VLAFlowMatching.denoise_step(
            model,
            prefix_pad_masks=torch.ones(2, 5, dtype=torch.bool),
            past_key_values=cache,
            x_t=actions,
            timestep=torch.ones(2),
        )
        assert torch.isfinite(output).all()
        for layer in cache.layers:
            assert layer.get_seq_length() == 5
            torch.testing.assert_close(layer.keys, prefix)
            torch.testing.assert_close(layer.values, prefix)
