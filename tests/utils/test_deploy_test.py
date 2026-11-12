"""验证部署回放的坐标、噪声可复现性和训练状态隔离。"""

import json
import random
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from lerobot.configs.default import DatasetConfig
from lerobot.configs.deploy_test import DeployTestConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.ema import EMA, WarmupEMAConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors
from lerobot.utils.deploy_test import (
    DeploymentReplay,
    ReplayObservation,
    action_distances,
    should_run_deploy_test,
    summarize_predictions,
)
from lerobot.utils.random_utils import get_rng_state, set_rng_state


def replay_config() -> DiffusionConfig:
    """真实处理器配合小尺寸输入，无需加载网络和 GPU。"""
    return DiffusionConfig(
        device="cpu",
        push_to_hub=False,
        use_relative_pose=True,
        serial_observation=True,
        horizon=16,
        n_action_steps=8,
        resize_shape=(8, 8),
        resize_mode="letterbox",
        crop_ratio=1,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (7,)),
            "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 8, 8)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        normalization_mapping=dict.fromkeys(FeatureType, NormalizationMode.IDENTITY),
    )


def write_run(root: Path, name: str, count: int) -> Path:
    """生成与实机记录同结构的数据，state 和 capture_tcp 表达同一物理位置。"""
    run = root / name
    run.mkdir(parents=True)
    (run / "target.txt").write_text("x=1, y=0, z=0")
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "policy": {
                    "pose_reference": "episode_start_tcp",
                    "captured_frames": 1,
                    "scheduler": "DDPM",
                    "n_obs_steps": 2,
                    "n_action_steps": 8,
                    "num_inference_steps": 8,
                },
                "config": {"policy": {"seed": 0}},
            }
        )
    )
    for index in range(count):
        sample = run / "inference_inputs" / f"episode_000001_request_{index + 1:06d}"
        sample.mkdir(parents=True)
        capture = np.eye(4)
        capture[0, 3] = 0.1
        observation = {
            "episode_id": 1,
            "request_id": index + 1,
            "pose_reference": "episode_start_tcp",
            "captured_frames": 1,
            "images": ["00.jpg"],
            "states": [[0.1, 0, 0, 0, 0, 0, 1]],
            "anchor": np.eye(4).tolist(),
            "capture_tcp": capture.tolist(),
        }
        (sample / "observation.json").write_text(json.dumps(observation))
        Image.new("RGB", (8, 8), (10, 20, 30)).save(sample / "00.jpg")
    return run


class ReplayPolicy(torch.nn.Module):
    """输出合法的内部旋转向量动作；保留调用记录以检查两套权重使用同一噪声。"""

    def __init__(self, config: DiffusionConfig) -> None:
        super().__init__()
        self.config = config
        self.weight = torch.nn.Parameter(torch.tensor(0.03))
        self.child = torch.nn.Linear(1, 1)
        self.diffusion = SimpleNamespace(
            noise_scheduler=SimpleNamespace(timesteps=[100]), num_inference_steps=100
        )
        self._queues = {"action": deque([torch.tensor(123)])}
        self.noises = []
        self.fail_at = None

    def reset(self) -> None:
        self._queues = {"action": deque()}

    def predict_action_chunk(self, batch: dict) -> torch.Tensor:
        assert not self.training and not self.child.training
        assert batch["observation.state"].shape == (1, 2, 14)
        assert batch["observation.images.front"].shape == (1, 2, 3, 8, 8)
        assert batch["observation.images.front"].max() <= 1
        assert self.diffusion.num_inference_steps == 8
        assert not self._queues["action"]
        self._queues["action"].append(torch.tensor(456))
        self.diffusion.noise_scheduler.timesteps.append(8)
        noise = torch.rand(()) + np.random.random() + random.random()
        self.noises.append(noise.item())
        if self.fail_at == len(self.noises):
            raise RuntimeError("test inference failure")
        actions = batch["observation.state"][:, -1:, 7:].expand(-1, 8, -1).clone()
        actions[..., 0] = self.weight + noise * 0.001
        return actions


@pytest.mark.parametrize("offset, expected_progress", [(0.2, 0.2), (-0.2, -0.2), (1.5, 0.5), (0, 0)])
def test_rotated_anchor_distances(offset: float, expected_progress: float) -> None:
    # 参考系 x 轴旋转到 base 的 y 轴；平移保证直接相减与错误累计都会失败。
    anchor = np.array([[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]], dtype=float)
    observation = ReplayObservation("s", 1, 1, Path("unused"), np.zeros(7), anchor, anchor.copy())
    actions = np.zeros((8, 7))
    actions[:, 0] = offset
    result = action_distances(actions, observation, np.array([2, 4, 4]))
    assert result["current_distance_m"] == 1
    assert result["progress_m"] == pytest.approx(expected_progress)
    assert result["approaching"] is (expected_progress > 0)
    assert result["endpoint_distance_m"] == pytest.approx(1 - expected_progress)
    np.testing.assert_allclose(result["tcp_base_xyz"], np.tile([2, 3 + offset, 4], (8, 1)))
    assert len(result["distances_m"]) == len(result["approaching_per_step"]) == 8


@pytest.mark.parametrize("actions", [np.zeros((8, 10)), np.zeros((0, 7)), np.full((8, 7), np.nan)])
def test_invalid_actions(actions: np.ndarray) -> None:
    observation = ReplayObservation("s", 1, 1, Path("unused"), np.zeros(7), np.eye(4), np.eye(4))
    with pytest.raises(ValueError, match="deploy_test"):
        action_distances(actions, observation, np.zeros(3))


@pytest.mark.parametrize("failure", [False, True])
def test_replay_all_samples_ema_rng_and_state(tmp_path: Path, failure: bool) -> None:
    config = replay_config()
    root = tmp_path / "data"
    write_run(root, "run_a", 2)
    write_run(root, "run_b", 1)
    replay = DeploymentReplay(root, config)
    policy = ReplayPolicy(config)
    policy.train()
    policy.child.eval()
    ema = EMA(policy, WarmupEMAConfig())
    ema.averages["weight"].fill_(0.2)
    pre, post = make_diffusion_pre_post_processors(config)
    # 模拟训练处理器已经使用过的情况，原始锚点不能被测试样本覆盖。
    pre(
        {
            "observation.state": torch.tensor([0.4, 0, 0, 0, 0, 0, 1]),
            "observation.images.front": torch.zeros(3, 8, 8),
        }
    )
    original_anchor = pre.steps[-2].anchor.current
    original_queues = policy._queues
    original_scheduler = policy.diffusion.noise_scheduler
    modes = [module.training for module in policy.modules()]
    state = {key: value.clone() for key, value in policy.state_dict().items()}
    rng = get_rng_state()
    expected = (random.random(), np.random.random(), torch.rand(3))
    set_rng_state(rng)
    policy.fail_at = 5 if failure else None  # 在 EMA 已换入参数后抛错，检查恢复逻辑。
    output = tmp_path / "output"
    if failure:
        with pytest.raises(RuntimeError, match="test inference failure"):
            replay.evaluate(policy, pre, post, output, 1000, ema=ema)
        assert not output.exists()
    else:
        metrics = replay.evaluate(policy, pre, post, output, 1000, ema=ema)
        assert metrics["deploy_test/live/overall/count"] == 3
        assert metrics["deploy_test/ema/overall/count"] == 3
        assert metrics["deploy_test/live/run_a/count"] == 2
        assert policy.noises[:3] == policy.noises[3:]
        assert (
            metrics["deploy_test/ema/overall/endpoint_distance_m"]
            < metrics["deploy_test/live/overall/endpoint_distance_m"]
        )
        report = json.loads((output / "deploy_test/step_001000/predictions.json").read_text())
        assert len(report["weights"]["live"]) == len(report["weights"]["ema"]) == 3
        expected_mean = np.mean([item["endpoint_distance_m"] for item in report["weights"]["live"]])
        assert metrics["deploy_test/live/overall/endpoint_distance_m"] == pytest.approx(expected_mean)
        again = replay.evaluate(policy, pre, post, output, 2000, ema=ema)
        assert again == metrics
    assert policy._queues is original_queues
    assert policy._queues["action"][0].item() == 123
    assert policy.diffusion.noise_scheduler is original_scheduler
    assert original_scheduler.timesteps == [100]
    assert policy.diffusion.num_inference_steps == 100
    assert [module.training for module in policy.modules()] == modes
    assert pre.steps[-2].anchor.current is original_anchor
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    assert random.random() == expected[0]
    assert np.random.random() == expected[1]
    torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)


def test_live_only_with_shared_anchor_and_no_trackio(tmp_path: Path) -> None:
    config = replay_config()
    write_run(tmp_path / "data", "run", 1)
    replay = DeploymentReplay(tmp_path / "data", config)
    pre, post = make_diffusion_pre_post_processors(config)
    result = replay.evaluate(ReplayPolicy(config), pre, post, tmp_path / "output", 3)
    assert all(key.startswith("deploy_test/live/") for key in result)
    # state 的 0.1 米平移必须由复制后仍关联的前后处理器还原。
    assert 0.03 < result["deploy_test/live/overall/progress_m"] < 0.04
    assert (tmp_path / "output/deploy_test/step_000003/summary.json").is_file()


@pytest.mark.parametrize(
    "change",
    [
        "missing_target",
        "bad_target",
        "missing_manifest",
        "missing_observation",
        "missing_image",
        "bad_image",
        "bad_state",
        "bad_anchor",
        "bad_reference",
        "bad_scheduler",
        "bad_seed",
        "bad_steps",
        "bad_actions",
    ],
)
def test_invalid_replay_fails_before_inference(tmp_path: Path, change: str) -> None:
    run = write_run(tmp_path, "run", 2)
    observation = run / "inference_inputs/episode_000001_request_000002/observation.json"
    image = observation.parent / "00.jpg"
    if change == "missing_target":
        (run / "target.txt").unlink()
    elif change == "bad_target":
        (run / "target.txt").write_text("x=nan, y=0, z=0")
    elif change == "missing_manifest":
        (run / "manifest.json").unlink()
    elif change == "missing_observation":
        observation.unlink()
    elif change == "missing_image":
        image.unlink()
    elif change == "bad_image":
        Image.new("RGB", (7, 8)).save(image)
    elif change in ("bad_state", "bad_anchor", "bad_reference"):
        value = json.loads(observation.read_text())
        if change == "bad_state":
            value["states"][0][0] = float("inf")
        elif change == "bad_anchor":
            value["anchor"][0][0] = 2
        else:
            value["pose_reference"] = "current_tcp"
        observation.write_text(json.dumps(value))
    else:
        manifest_path = run / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if change == "bad_scheduler":
            manifest["policy"]["scheduler"] = "DDIM"
        elif change == "bad_seed":
            manifest["config"]["policy"]["seed"] = None
        elif change == "bad_steps":
            manifest["policy"]["num_inference_steps"] = 0
        else:
            manifest["policy"]["n_action_steps"] = 16
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, FileNotFoundError), match="deploy_test|target.txt"):
        DeploymentReplay(tmp_path, replay_config())


def test_empty_dataset_and_incompatible_features(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="没有找到"):
        DeploymentReplay(tmp_path, replay_config())
    config = replay_config()
    config.output_features["action"] = PolicyFeature(FeatureType.ACTION, (14,))
    with pytest.raises(ValueError, match="7 维"):
        DeploymentReplay(tmp_path, config)


def test_overlapping_output_rejected(tmp_path: Path) -> None:
    write_run(tmp_path, "run", 1)
    replay = DeploymentReplay(tmp_path, replay_config())
    with pytest.raises(ValueError, match="不能与测试数据重叠"):
        replay.evaluate(None, None, None, tmp_path, 1000)


def test_summary_weights_observations_equally() -> None:
    predictions = [
        {"endpoint_distance_m": distance, "progress_m": 1 - distance, "approaching": distance < 1}
        for distance in [0.5, 0.5, 2]
    ]
    assert summarize_predictions(predictions) == {
        "count": 3,
        "endpoint_distance_m": 1,
        "progress_m": 0,
        "approach_ratio": 2 / 3,
    }


@pytest.mark.parametrize("main_process", [True, False])
@pytest.mark.parametrize("step", [0, 999, 1000, 19466])
def test_training_hook_cadence_and_main_rank(
    tmp_path: Path, monkeypatch, main_process: bool, step: int
) -> None:
    from lerobot.scripts import lerobot_train

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="dummy/test"),
        output_dir=tmp_path,
        steps=19466,
        deploy_test=DeployTestConfig(enable=True),
    )
    monkeypatch.setattr(lerobot_train, "is_main_process", lambda: main_process)
    replay, accelerator, logger = Mock(), Mock(), Mock()
    replay.evaluate.return_value = {"deploy_test/live/overall/endpoint_distance_m": 0.1}
    lerobot_train.run_deployment_test(cfg, step, replay, Mock(), Mock(), Mock(), accelerator, None, logger)
    due = step in (1000, 19466)
    assert replay.evaluate.call_count == int(due and main_process)
    assert logger.log_dict.call_count == int(due and main_process)
    assert accelerator.wait_for_everyone.call_count == int(due)
    if due and main_process:
        assert logger.log_dict.call_args.kwargs == {"step": step, "mode": "eval"}


def test_disabled_and_final_periodic_step() -> None:
    assert not should_run_deploy_test(DeployTestConfig(), 1000, 1000)
    enabled = DeployTestConfig(enable=True)
    assert [step for step in range(2001) if should_run_deploy_test(enabled, step, 2000)] == [1000, 2000]


def test_training_hook_synchronizes_after_failure(tmp_path: Path, monkeypatch) -> None:
    from lerobot.scripts import lerobot_train

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="dummy/test"),
        output_dir=tmp_path,
        deploy_test=DeployTestConfig(enable=True),
    )
    monkeypatch.setattr(lerobot_train, "is_main_process", lambda: True)
    replay, accelerator = Mock(), Mock()
    replay.evaluate.side_effect = RuntimeError("test inference failure")
    with pytest.raises(RuntimeError, match="test inference failure"):
        lerobot_train.run_deployment_test(cfg, 1000, replay, Mock(), Mock(), Mock(), accelerator, None, None)
    accelerator.wait_for_everyone.assert_called_once()


@pytest.mark.parametrize("incomplete", [False, True])
def test_real_history_distance_evaluation(tmp_path: Path, incomplete: bool) -> None:
    """距离评估使用保存的真实两帧历史，并拒绝缺帧窗口。"""
    run = write_run(tmp_path, "run", 1)
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["policy"]["captured_frames"] = 2
    manifest_path.write_text(json.dumps(manifest))
    file = next((run / "inference_inputs").glob("*/observation.json"))
    value = json.loads(file.read_text())
    value["captured_frames"] = 2
    value["states"] = [[0.4, 0, 0, 0, 0, 0, 0.2], *value["states"]]
    value["images"] = ["previous.jpg", "00.jpg"]
    Image.new("RGB", (8, 8), (0, 0, 0)).save(file.parent / "previous.jpg")
    if incomplete:
        value["states"].pop(0)
    file.write_text(json.dumps(value))
    cfg = replay_config()
    cfg.serial_observation = False
    if incomplete:
        with pytest.raises(ValueError, match="states"):
            DeploymentReplay(run, cfg)
        return
    replay = DeploymentReplay(run, cfg)
    policy = ReplayPolicy(cfg)
    pre, post = make_diffusion_pre_post_processors(cfg)
    recorded = replay.runs[0].observations[0]
    assert recorded.state.shape == (2, 7) and len(recorded.images) == 2
    # 两帧原始状态必须保持不同，不能退化为重复当前观测。
    np.testing.assert_allclose(recorded.state[:, 0], [0.4, 0.1])
    metrics = replay.evaluate(policy, pre, post, tmp_path / "output", 1000)
    assert metrics and len(policy.noises) == 1
    predictions = json.loads((tmp_path / "output/deploy_test/step_001000/predictions.json").read_text())
    assert predictions
