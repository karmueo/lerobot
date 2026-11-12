"""部署测试配置的 YAML/JSON 兼容性及策略限制。"""

from pathlib import Path

import draccus
import pytest

from lerobot.configs.default import DatasetConfig
from lerobot.configs.deploy_test import DeployTestConfig
from lerobot.configs.parallelism import ParallelismConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig


def test_old_config_and_round_trip(tmp_path: Path) -> None:
    cfg = draccus.decode(TrainPipelineConfig, {"dataset": {"repo_id": "dummy/test"}})
    assert cfg.deploy_test == DeployTestConfig(False, "outputs/deploy/rm75b", 1000)
    path = tmp_path / "training.yaml"
    path.write_text(
        "dataset:\n  repo_id: dummy/test\n"
        "deploy_test:\n  enable: true\n  test_data: custom/deploy\n  test_steps: 123\n"
    )
    parsed = draccus.parse(TrainPipelineConfig, config_path=path, args=[])
    assert parsed.deploy_test == DeployTestConfig(True, "custom/deploy", 123)
    assert draccus.decode(TrainPipelineConfig, draccus.encode(parsed)).deploy_test == parsed.deploy_test


@pytest.mark.parametrize("interval", [0, -1, 1.5, True])
def test_invalid_interval(interval: object) -> None:
    with pytest.raises(ValueError, match="test_steps"):
        DeployTestConfig(test_steps=interval)


def test_invalid_data_path() -> None:
    with pytest.raises(ValueError, match="test_data"):
        DeployTestConfig(test_data=" ")


@pytest.mark.parametrize("mode", ["missing", "absolute", "dual_arm", "sharded"])
def test_incompatible_policy_rejected(mode: str) -> None:
    config = DeployTestConfig(enable=True)
    policy = DiffusionConfig(use_relative_pose=True, serial_observation=True)
    if mode == "absolute":
        policy.use_relative_pose = False
    elif mode == "dual_arm":
        policy.relative_pose_state_starts = [0, 7]
    with pytest.raises(ValueError, match="deploy_test"):
        config.validate_policy(None if mode == "missing" else policy, is_sharded=mode == "sharded")


def test_pipeline_validation_rejects_sharding(monkeypatch, tmp_path: Path) -> None:
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="dummy/test"),
        policy=DiffusionConfig(use_relative_pose=True, serial_observation=True, push_to_hub=False),
        deploy_test=DeployTestConfig(enable=True),
        parallelism=ParallelismConfig(dp_shard=-1),
        output_dir=tmp_path / "new",
    )
    monkeypatch.setattr(cfg, "_resolve_pretrained_from_cli", lambda: None)
    with pytest.raises(ValueError, match="deploy_test 不支持分片训练"):
        cfg.validate()


def test_disabled_does_not_require_policy_or_files() -> None:
    DeployTestConfig(test_data="does/not/exist").validate_policy(None, is_sharded=True)


def test_real_history_policy_supported() -> None:
    """双参考系真实两帧观测可以启用距离评估。"""
    DeployTestConfig(enable=True).validate_policy(
        DiffusionConfig(use_relative_pose=True, serial_observation=False, n_obs_steps=2), is_sharded=False
    )
