"""验证移除部署回放后，旧训练检查点仍可加载和重新保存。"""

import json
from pathlib import Path
from typing import Any

import pytest

from lerobot.configs import train as train_config
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TRAIN_CONFIG_NAME, TrainPipelineConfig
from lerobot.policies.act.configuration_act import ACTConfig


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("source", ["file", "directory", "hub"])
def test_load_checkpoint_with_legacy_deploy_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool, source: str
) -> None:
    """本地及 Hub 旧配置均可忽略回放字段，并保留其他配置与 CLI 覆盖。"""
    original = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="test/legacy-checkpoint"),
        policy=ACTConfig(device="cpu"),
        output_dir=tmp_path / "training-output",
        steps=1000,
        eval_steps=100,
        eval_seed=42,
    )
    original.save_pretrained(tmp_path)
    config_path = tmp_path / TRAIN_CONFIG_NAME
    payload = json.loads(config_path.read_text())
    # 旧版即使关闭回放，也会在保存检查点时写入完整配置。
    payload["deploy_test"] = {
        "enable": enabled,
        "test_data": "outputs/deploy/missing-recordings",
        "test_steps": 1000,
    }
    serialized = json.dumps(payload)
    config_path.write_text(serialized)

    target: str | Path = config_path
    if source == "directory":
        target = tmp_path
    elif source == "hub":
        target = "test/legacy-checkpoint"

        def fake_download(*, repo_id: str, filename: str, **kwargs: Any) -> str:
            """使用本地旧配置模拟 Hub 下载，避免测试依赖网络。"""
            assert repo_id == target
            assert filename == TRAIN_CONFIG_NAME
            return str(config_path)

        monkeypatch.setattr(train_config, "hf_hub_download", fake_download)

    loaded = TrainPipelineConfig.from_pretrained(target, cli_args=["--resume=true", "--steps=123"])
    expected = original.to_dict()
    expected.update(resume=True, steps=123)
    assert loaded.to_dict() == expected
    assert config_path.read_text() == serialized

    # 迁移只影响内存中的配置，重新保存时使用当前格式且能再次加载。
    migrated_dir = tmp_path / "migrated"
    loaded.save_pretrained(migrated_dir)
    saved = json.loads((migrated_dir / TRAIN_CONFIG_NAME).read_text())
    assert "deploy_test" not in saved
    assert TrainPipelineConfig.from_pretrained(migrated_dir).to_dict() == expected
