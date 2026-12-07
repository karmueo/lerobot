"""验证 SmolVLA 的预训练覆盖、七维处理器恢复与多种子物理误差。"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from lerobot.configs import FeatureType, PolicyFeature, parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from scripts.eval_smolvla_handumi_tcp import evaluate_actions, validate_processors
from tests.scripts.test_train_dp_handumi_tcp import training_capture as training_capture

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("recipe", ["train", "smoke"])
def test_pretrained_recipe_clears_old_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recipe: str
) -> None:
    """真实走wrapper与validate，显式null必须清空基础模型的六维三相机声明。"""
    base = tmp_path / "base"
    original = SmolVLAConfig(
        device="cpu",
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (6,)),
            **{
                f"observation.images.camera{i}": PolicyFeature(FeatureType.VISUAL, (3, 480, 640))
                for i in (1, 2, 3)
            },
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
    )
    original.save_pretrained(base)
    saved = (base / "config.json").read_bytes()
    config = yaml.safe_load((REPO / f"scripts/config/umi/smolvla_handumi_tcp_{recipe}.yaml").read_text())
    config["policy"]["path"] = str(base)
    config["policy"]["device"] = "cpu"
    config["output_dir"] = str(tmp_path / "output")
    local = tmp_path / "recipe.yaml"
    local.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(parser, "_config_path_args", {})
    monkeypatch.setattr(parser, "_config_yaml_overrides", {})
    monkeypatch.setattr(sys, "argv", ["test", f"--config_path={local}"])

    @parser.wrap()
    def parse_recipe(cfg: TrainPipelineConfig) -> TrainPipelineConfig:
        """走与真实训练相同的路径提取、配置加载和覆盖流程。"""
        cfg.validate()
        return cfg

    loaded = parse_recipe()
    assert isinstance(loaded.policy, SmolVLAConfig)
    assert loaded.policy.input_features is None
    assert loaded.policy.pretrained_path == base
    assert loaded.policy.pretrained_revision == config["policy"]["pretrained_revision"]
    assert loaded.policy.n_action_steps == 10 and loaded.policy.chunk_size == 50
    assert loaded.policy.train_expert_only and loaded.policy.freeze_vision_encoder
    assert loaded.rename_map == {"observation.images.front": "observation.images.camera1"}
    assert loaded.batch_size * len(loaded.gpu_ids) * loaded.accelerator.gradient_accumulation.steps == 32
    # 仓库按微批次计step，验收预算必须按实际优化器更新次数解释。
    updates = 100 if recipe == "smoke" else 30000
    assert loaded.steps // loaded.accelerator.gradient_accumulation.steps == updates
    assert (base / "config.json").read_bytes() == saved


@pytest.mark.parametrize("equals", [False, True])
def test_launcher_outside_repository(
    tmp_path: Path, training_capture: tuple[Path, dict[str, str]], equals: bool
) -> None:
    """从仓库外传带空格的相对路径，仍保留双卡配置和独立输出目录。"""
    config = tmp_path / "smolvla smoke.yaml"
    config.write_bytes((REPO / "scripts/config/umi/smolvla_handumi_tcp_smoke.yaml").read_bytes())
    capture, environment = training_capture
    args = [f"--config_path={config.name}"] if equals else ["--config_path", config.name]
    subprocess.run(
        ["bash", str(REPO / "scripts/train_smolvla_handumi_tcp.sh"), *args],
        cwd=tmp_path,
        env=environment,
        check=True,
    )
    command = capture.read_text().splitlines()
    assert "--nproc-per-node=2" in command
    assert f"--config_path={config}" in command
    assert command[-1].startswith("--output_dir=outputs/train/smolvla_handumi_tcp_smoke_")
    assert json.loads(capture.with_suffix(".json").read_text())["CUDA_VISIBLE_DEVICES"] == "0,1"


class IdentityProcessor:
    """指标单测保留物理动作，不引入模型或分词器下载。"""

    def reset(self) -> None:
        pass

    def __call__(self, value: Any) -> Any:
        return value


def action_fixture() -> tuple[dict[str, Any], list[dict[str, int]]]:
    """构造当前帧起的完整动作标签，锚点故意不从零开始以检查时间对齐。"""
    return {
        "index": torch.tensor([17]),
        "episode_index": torch.tensor([2]),
        "action": torch.zeros(1, 50, 7),
        "action_is_pad": torch.zeros(1, 50, dtype=torch.bool),
    }, [{"episode": 2, "anchor": 17, "relative_index": 0}]


def test_windows_predict_once_and_restore_rng() -> None:
    """远期误差不污染前10步；每种子只预测一次，评估不消耗调用方随机流。"""
    calls = []

    def predict(batch: dict[str, Any]) -> torch.Tensor:
        calls.append(torch.rand(1))
        prediction = torch.zeros(1, 50, 7)
        prediction[:, 10:, 0] = 1
        return prediction

    policy = SimpleNamespace(
        config=SimpleNamespace(device="cpu", chunk_size=50, n_action_steps=10),
        reset=lambda: None,
        predict_action_chunk=predict,
    )
    raw, windows = action_fixture()
    identity = IdentityProcessor()
    state = torch.get_rng_state().clone()
    metrics, predictions = evaluate_actions(policy, [raw], windows, [], {}, identity, identity)
    assert torch.equal(state, torch.get_rng_state())
    assert len(calls) == 3 and len(predictions) == 3
    assert metrics["executed"]["overall"]["position_m"]["mean"] == 0
    assert metrics["full_chunk"]["overall"]["position_m"]["mean"] == pytest.approx(0.8)
    assert set(metrics["full_chunk"]["per_seed"]) == {"0", "1", "2"}
    repeated, repeated_predictions = evaluate_actions(policy, [raw], windows, [], {}, identity, identity)
    assert repeated == metrics and repeated_predictions == predictions
    assert all(torch.equal(first, second) for first, second in zip(calls[:3], calls[3:], strict=True))


@pytest.mark.parametrize("corruption", ["padding", "anchor", "nan"])
def test_invalid_action_windows_rejected(corruption: str) -> None:
    """拒绝完整窗口中的补帧、错误锚点和非有限动作，不能静默产生指标。"""
    raw, windows = action_fixture()
    if corruption == "padding":
        raw["action_is_pad"][0, -1] = True
    elif corruption == "anchor":
        raw["index"][0] += 1
    else:
        raw["action"][0, 0, 0] = float("nan")
    policy = SimpleNamespace(
        config=SimpleNamespace(device="cpu", chunk_size=50, n_action_steps=10),
        reset=lambda: None,
        predict_action_chunk=lambda batch: torch.zeros(1, 50, 7),
    )
    identity = IdentityProcessor()
    with pytest.raises(ValueError):
        evaluate_actions(policy, [raw], windows, [], {}, identity, identity)


def test_processor_roundtrip_and_missing_statistics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """真实保存恢复七维统计与newline/tokenizer步骤，缺失统计时必须拒绝评估。"""
    from lerobot.processor import tokenizer_processor

    class Tokenizer:
        """仅替代外部词表，归一化与处理器保存加载仍使用真实实现。"""

        def save_pretrained(self, path: Path) -> None:
            """保存最小词表标记，恢复时仍由本测试的本地分词器替身加载。"""
            path.mkdir(parents=True, exist_ok=True)
            (path / "tokenizer_config.json").write_text("{}")

        def __call__(self, text: list[str], **kwargs: Any) -> dict[str, torch.Tensor]:
            assert all(item.endswith("\n") for item in text)
            return {
                key: torch.ones(len(text), 4, dtype=torch.long) for key in ("input_ids", "attention_mask")
            }

    monkeypatch.setattr(
        tokenizer_processor.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Tokenizer()
    )
    cfg = SmolVLAConfig(
        device="cpu",
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (7,)),
            "observation.images.camera1": PolicyFeature(FeatureType.VISUAL, (3, 16, 16)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
    )
    stats = {
        key: {"mean": torch.arange(7).float(), "std": torch.ones(7) * 2}
        for key in ("observation.state", "action")
    }
    pre, post = make_smolvla_pre_post_processors(cfg, stats)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    pre, post = make_pre_post_processors(cfg, pretrained_path=tmp_path)
    validate_processors(pre, post, cfg)
    action = torch.rand(1, 50, 7)
    prepared = pre(
        {"observation.state": torch.zeros(1, 7), "action": action.clone(), "task": ["Pick and place"]}
    )
    assert prepared["observation.language.tokens"].shape == (1, 4)
    torch.testing.assert_close(post(prepared["action"]), action)
    normalizer = next(step for step in pre.steps if hasattr(step, "_tensor_stats"))
    state = normalizer.state_dict()
    # 显式删掉整项特征，模拟底层可能原样透传的损坏检查点。
    normalizer.load_state_dict({key: value for key, value in state.items() if not key.startswith("action.")})
    with pytest.raises(ValueError, match="action.mean"):
        validate_processors(pre, post, cfg)
