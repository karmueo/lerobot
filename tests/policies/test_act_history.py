"""检查 ACT 历史窗口的采样、训练和在线推理。"""

from unittest.mock import patch

import pytest
import torch
from torch import Tensor

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

pytestmark = pytest.mark.base
IMAGE = "observation.images.right_wrist"


def make_policy(steps: int, visual: bool = False) -> ACTPolicy:
    """用小型 Transformer 保留真实的 VAE、时间编码和动作队列。"""
    torch.manual_seed(42)
    features = {OBS_STATE: PolicyFeature(FeatureType.STATE, (8,))}
    if visual:
        features[IMAGE] = PolicyFeature(FeatureType.VISUAL, (3, 32, 32))
    else:
        features[OBS_ENV_STATE] = PolicyFeature(FeatureType.ENV, (4,))
    return ACTPolicy(
        ACTConfig(
            device="cpu",
            n_obs_steps=steps,
            chunk_size=4,
            n_action_steps=2,
            input_features=features,
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (8,))},
            dim_model=32,
            n_heads=4,
            dim_feedforward=64,
            n_encoder_layers=1,
            n_decoder_layers=1,
            n_vae_encoder_layers=1,
            pretrained_backbone_weights=None,
        )
    )


def test_act_history_indices() -> None:
    """观测只取当前及过去帧，动作仍从当前标签开始。"""
    assert ACTConfig(device="cpu").observation_delta_indices is None
    cfg = ACTConfig(device="cpu", n_obs_steps=3, chunk_size=4, n_action_steps=2)
    assert cfg.observation_delta_indices == [-2, -1, 0]
    assert cfg.action_delta_indices == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="n_obs_steps"):
        ACTConfig(device="cpu", n_obs_steps=0)


def test_act_vae_uses_current_state() -> None:
    """VAE 后验只使用每个样本的当前状态，防止误取窗口中的历史帧。"""
    policy = make_policy(3)
    # 各样本、各帧取值互不相同，便于发现批次维或时间维索引错误。
    states = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)
    projection = policy.model.vae_encoder_robot_state_input_proj
    with patch.object(projection, "forward", wraps=projection.forward) as project_state:
        policy(
            {
                OBS_STATE: states,
                OBS_ENV_STATE: torch.zeros(2, 3, 4),
                ACTION: torch.zeros(2, 4, 8),
                "action_is_pad": torch.zeros(2, 4, dtype=torch.bool),
            }
        )
    project_state.assert_called_once()
    torch.testing.assert_close(project_state.call_args.args[0], states[:, -1])


def test_act_history_training() -> None:
    """验证两帧图像和状态都有梯度，前一帧确实参与策略预测。"""
    policy = make_policy(2, visual=True)
    state = torch.randn(2, 2, 8, requires_grad=True)
    image = torch.rand(2, 2, 3, 32, 32, requires_grad=True)
    loss, _ = policy(
        {
            OBS_STATE: state,
            IMAGE: image,
            ACTION: torch.randn(2, 4, 8),
            "action_is_pad": torch.zeros(2, 4, dtype=torch.bool),
        }
    )
    loss.backward()
    assert torch.isfinite(loss)
    for value in (state, image):
        assert value.grad is not None
        assert (value.grad.flatten(2).abs().sum(dim=(0, 2)) > 0).all()
    assert policy.model.time_embed.weight.grad.abs().sum() > 0
    obs = {OBS_STATE: state.detach(), IMAGE: image.detach()}
    chunk = policy.predict_action_chunk(obs)
    assert chunk.shape == (2, 4, 8)
    for key in obs:
        # 仅交换时间顺序，检查模型可以区分同一组帧的先后。
        assert not torch.allclose(chunk, policy.predict_action_chunk({**obs, key: obs[key].flip(1)}))
    with pytest.raises(ValueError, match="window"):
        policy.predict_action_chunk({**obs, IMAGE: image[:, :1]})


def test_act_history_stream() -> None:
    """显式窗口不改变缓存，动作出队时也要记录中间帧，重置后不能串回合。"""
    policy = make_policy(3)
    frames = [{OBS_STATE: torch.randn(2, 8), OBS_ENV_STATE: torch.randn(2, 4)} for _ in range(3)]

    def window(*indices: int) -> dict[str, Tensor]:
        """按指定帧顺序构造离线参考窗口。"""
        return {k: torch.stack([frames[i][k] for i in indices], 1) for k in frames[0]}

    first = policy.predict_action_chunk(window(0, 0, 0))
    last = policy.predict_action_chunk(window(0, 1, 2))
    torch.testing.assert_close(policy.select_action(frames[0]), first[:, 0])
    torch.testing.assert_close(policy.select_action(frames[1]), first[:, 1])
    torch.testing.assert_close(policy.select_action(frames[2]), last[:, 0])
    policy.reset()
    torch.testing.assert_close(policy.predict_action_chunk(frames[0]), first)
    policy.predict_action_chunk(window(2, 2, 2))
    policy.predict_action_chunk(frames[1])
    torch.testing.assert_close(policy.predict_action_chunk(frames[2]), last)
