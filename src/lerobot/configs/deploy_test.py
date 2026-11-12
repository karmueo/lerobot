"""训练期间离线回放实机观测的配置。"""

from dataclasses import dataclass

from .policies import PreTrainedConfig


@dataclass
class DeployTestConfig:
    """按训练步数测试固定部署观测；距离和接近量均以米为单位。"""

    enable: bool = False
    test_data: str = "outputs/deploy/rm75b"
    test_steps: int = 1000

    def __post_init__(self) -> None:
        """拒绝无效间隔，避免开启后静默跳过测试。"""
        if type(self.enable) is not bool:
            raise ValueError("deploy_test.enable 必须是布尔值")
        if type(self.test_steps) is not int or self.test_steps <= 0:
            raise ValueError("deploy_test.test_steps 必须是正整数")
        if not isinstance(self.test_data, str) or not self.test_data.strip():
            raise ValueError("deploy_test.test_data 必须是非空目录路径")

    def validate_policy(self, policy: PreTrainedConfig | None, *, is_sharded: bool) -> None:
        """支持单臂 episode_start_tcp Diffusion 的串行或真实历史观测，分片模型不能仅在主进程推理。"""
        if not self.enable:
            return
        if is_sharded:
            raise ValueError("deploy_test 不支持分片训练，请使用单卡或 DDP")
        if (
            policy is None
            or policy.type != "diffusion"
            or not getattr(policy, "use_relative_pose", False)
            or getattr(policy, "relative_pose_state_starts", None) != [0]
            or getattr(policy, "relative_pose_action_starts", None) not in (None, [0])
        ):
            raise ValueError("deploy_test 仅支持单臂 episode_start_tcp 的双参考系相对位姿 Diffusion")
