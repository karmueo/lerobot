"""验证 ACT 的 YAML 启动、双窗口指标及 RM75B 观测窗口处理。"""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import draccus
import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from scripts.convert_rm75b_observations import center_crop_area, convert_runs
from scripts.eval_act_handumi_tcp import evaluate_actions, evaluate_l1
from scripts.eval_rm75b_observations import discover_runs, predict_record
from tests.scripts.test_convert_rm75b_observations import make_run
from tests.scripts.test_train_dp_handumi_tcp import training_capture as training_capture

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "scripts/config/umi/act_handumi_tcp_train.yaml"
SCRIPT = REPO / "scripts/train_act_handumi_tcp.sh"


@pytest.mark.parametrize("equals", [False, True])
def test_yaml_launcher(tmp_path: Path, training_capture: tuple[Path, dict[str, str]], equals: bool) -> None:  # noqa: F811
    """真实 shell 从仓库外读取带空格路径，GPU 顺序及 YAML 参数均交给公共启动器。"""
    # 同时覆盖默认单帧和双帧启动，不改写仓库中的训练配置。
    config = tmp_path / "act training.yaml"
    data = yaml.safe_load(CONFIG.read_text())
    steps = 2 if equals else 1
    if steps > 1:
        data["policy"]["n_obs_steps"] = steps
    config.write_text(yaml.safe_dump(data))
    cfg = draccus.parse(TrainPipelineConfig, config_path=config, args=[])
    assert isinstance(cfg.policy, ACTConfig)
    assert cfg.policy.n_obs_steps == steps
    assert cfg.policy.chunk_size == 50 and cfg.policy.n_action_steps == 10
    assert cfg.batch_size == 128 and cfg.gpu_ids == [0, 1]
    capture, environment = training_capture
    environment["CUDA_VISIBLE_DEVICES"] = "1"
    args = [f"--config_path={config.name}"] if equals else ["--config_path", config.name]
    subprocess.run(["bash", str(SCRIPT), *args], cwd=tmp_path, env=environment, check=True)
    command = capture.read_text().splitlines()
    assert "--nproc-per-node=2" in command
    assert f"--config_path={config}" in command
    assert command[-1].startswith("--output_dir=outputs/train/act_handumi_tcp_")
    assert json.loads(capture.with_suffix(".json").read_text())["CUDA_VISIBLE_DEVICES"] == "0,1"


@pytest.mark.parametrize(
    "args", [[], ["--config_path"], ["--config_path="], ["dataset"], ["--recipe", "baseline"]]
)
def test_invalid_training_arguments(args: list[str]) -> None:
    """不完整选项及旧 DP 位置参数应在调用 uv 前被拒绝。"""
    result = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True)
    assert result.returncode == 2


class IdentityProcessor:
    """为指标单测保留物理量；真实归一化由下方集成测试覆盖。"""

    def reset(self) -> None:
        pass

    def __call__(self, value: Any) -> Any:
        return value


def test_action_windows_predict_once() -> None:
    """远期误差不应进入前10步；ACT 从当前锚点开始且每个窗口仅预测一次。"""
    calls = []
    predicted = torch.zeros(2, 50, 7)
    predicted[:, 10:, 0] = 1

    def predict(batch: dict) -> torch.Tensor:
        calls.append(batch)
        return predicted

    policy = SimpleNamespace(
        config=SimpleNamespace(n_action_steps=10), reset=lambda: None, predict_action_chunk=predict
    )
    raw = {
        "index": torch.tensor([17, 103]),
        "episode_index": torch.tensor([0, 1]),
        "action": torch.zeros(2, 50, 7),
        "action_is_pad": torch.zeros(2, 50, dtype=torch.bool),
    }
    windows = [
        {"episode": 0, "anchor": 17, "relative_index": 0},
        {"episode": 1, "anchor": 103, "relative_index": 1},
    ]
    identity = IdentityProcessor()
    metrics, predictions = evaluate_actions(policy, [raw], windows, [], {}, identity, identity)
    assert len(calls) == 1 and len(predictions) == 2
    assert metrics["executed"]["overall"]["position_m"]["mean"] == 0
    assert metrics["full_chunk"]["overall"]["position_m"]["mean"] == pytest.approx(0.8)
    assert len(metrics["full_chunk"]["per_step"]) == 50
    raw["action_is_pad"][0, -1] = True
    with pytest.raises(ValueError, match="padding"):
        evaluate_actions(policy, [raw], windows, [], {}, identity, identity)


def test_l1_weights_valid_elements() -> None:
    """末批与尾帧只按有效元素计权，避免 batch 大小和补帧影响指标。"""
    batches = []
    for values, valid in [([1.0, 2.0], [50, 50]), ([4.0], [1])]:
        batch = {
            "action": torch.zeros(len(values), 50, 7),
            "prediction": torch.tensor(values)[:, None, None].expand(-1, 50, 7),
            "action_is_pad": torch.arange(50)[None] >= torch.tensor(valid)[:, None],
        }
        batches.append(batch)
    result = evaluate_l1(
        SimpleNamespace(predict_action_chunk=lambda batch: batch["prediction"]),
        batches,
        [],
        {},
        IdentityProcessor(),
    )
    assert result["valid_elements"] == 101 * 7
    assert result["value"] == pytest.approx(154 / 101)


def test_training_image_crop() -> None:
    """1920×1080 应先去除上下各4像素，再做面积插值，不能直接拉伸。"""
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    image[:4] = 255
    image[-4:] = 255
    actual = center_crop_area(image, (134, 240))
    np.testing.assert_array_equal(actual, cv2.resize(image[4:1076], (240, 134), interpolation=cv2.INTER_AREA))
    assert actual.max() == 0


@pytest.mark.parametrize("steps", [1, 2])
def test_act_rm75b_roundtrip(tmp_path: Path, steps: int) -> None:
    """使用真实保存处理器验证历史帧选择、MEAN_STD、图像处理和10/50步坐标前缀。"""
    checkpoint = tmp_path / "checkpoint"
    cfg = ACTConfig(
        device="cpu",
        n_obs_steps=steps,
        chunk_size=50,
        n_action_steps=10,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (7,)),
            "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 134, 240)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
    )
    cfg.save_pretrained(checkpoint)
    stats = {
        "observation.state": {"mean": torch.arange(7).float(), "std": torch.full((7,), 2.0)},
        "action": {"mean": torch.zeros(7), "std": torch.ones(7)},
        "observation.images.front": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)},
    }
    pre, post = make_act_pre_post_processors(cfg, stats)
    pre.save_pretrained(checkpoint)
    post.save_pretrained(checkpoint)
    metadata = tmp_path / "dataset/meta/fastumi.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        json.dumps({"image_size": [134, 240], "image_preprocessing": "center_crop_inter_area"})
    )
    training = checkpoint / "training.yaml"
    training.write_text(
        yaml.safe_dump(
            {
                "dataset": {"root": str(metadata.parents[1])},
                "policy": json.loads((checkpoint / "config.json").read_text()),
            }
        )
    )
    source, _ = make_run(tmp_path / "raw", "run", [[0, 0, 0, 0, 0, 0, 0.9], [1, 0, 0, np.pi / 2, 0, 0, 0.2]])
    for name in ("00.jpg", "01.jpg"):
        Image.new("RGB", (1920, 1080), (255, 0, 0)).save(source.parent / name)
    adapted = tmp_path / "adapted"
    summary = convert_runs(tmp_path / "raw", adapted, checkpoint, config_path=training)
    assert summary["state_shape"] == [steps, 7] and summary["padded_observations"] == 0
    assert summary["effective_policy"]["type"] == "act"
    item = discover_runs(adapted, cfg)[0]["records"][0]
    record = item["record"]
    assert record["history"]["source_indices"] == list(range(2 - steps, 2))
    calls = []

    def predict(batch: dict) -> torch.Tensor:
        calls.append(batch)
        # 单帧省略时间维，两帧按采集顺序归一化，输出时间偏移不变。
        shape = (1,) if steps == 1 else (1, steps)
        assert batch["observation.state"].shape == (*shape, 7)
        assert batch["observation.images.front"].shape == (*shape, 3, 134, 240)
        states = torch.tensor([[0, 0, 0, 0, 0, 0, 0.9], [1, 0, 0, np.pi / 2, 0, 0, 0.2]])
        expected = (states[-steps:] - torch.arange(7)) / 2
        torch.testing.assert_close(batch["observation.state"].reshape(steps, 7), expected)
        images = batch["observation.images.front"].reshape(steps, 3, 134, 240)
        assert images[:, 0].mean() > 0.99
        assert images[:, 1:].max() < 0.01
        return torch.zeros(1, 50, 7)

    policy = SimpleNamespace(config=cfg, reset=lambda: None, predict_action_chunk=predict)
    short = predict_record(item["path"], record, policy, pre, post, 1000)
    full = predict_record(item["path"], record, policy, pre, post, 1000, True)
    assert short["tcp_base_m"] == full["tcp_base_m"][:10]
    np.testing.assert_allclose(full["tcp_base_m"], [[1, 2, 3]] * 50)
    assert full["time_offsets"] == list(range(50))
    assert len(calls) == 2
