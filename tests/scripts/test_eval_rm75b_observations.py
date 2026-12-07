"""离线推理的几何、归一化、独立请求和图表回归测试。"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors
from lerobot.processor.relative_pose_processor import axis_angle_to_matrix, dual_reference_state
from scripts.eval_rm75b_observations import (
    closest_target_point,
    discover_runs,
    make_figure,
    positions_in_base,
    predict_record,
    prepare_observation,
    write_plots,
)


@pytest.fixture
def sample(tmp_path: Path) -> tuple:
    """使用两个非交换旋转和非零平移，检测误用 base/current 参考系。"""
    cfg = DiffusionConfig(
        device="cpu",
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        use_relative_pose=True,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (7,)),
            "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 8, 12)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
    )
    stats = {
        "observation.state": {"min": torch.full((14,), -2.0), "max": torch.full((14,), 4.0)},
        "action": {"min": torch.full((7,), -2.0), "max": torch.full((7,), 4.0)},
        "observation.images.front": {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25)},
    }
    pre, post = make_diffusion_pre_post_processors(cfg, stats)
    anchor = np.eye(4)
    anchor[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    anchor[:3, 3] = [1, 2, 3]
    states = torch.tensor([[[1.0, 0, 0, np.pi / 2, 0, 0, 0.2]] * 2])
    current = np.eye(4)
    current[:3, :3] = axis_angle_to_matrix(states[0, -1, 3:6].double()).numpy()
    current[:3, 3] = states[0, -1, :3].numpy()
    model_state = dual_reference_state(states, [0], [-1])[0]
    record = {
        "episode_id": 1,
        "request_id": 10,
        "observation.state.episode_start_tcp": states[0].tolist(),
        "observation.state": model_state.tolist(),
        "observation.state.normalized": ((model_state + 2) / 3 - 1).tolist(),
        "base_from_episode_start_tcp": anchor.tolist(),
        "base_from_current_tcp": (anchor @ current).tolist(),
        "target.position.base": [1.0, 3.0, 4.0],
        "images": ["0.png", "1.png"],
        "history": {"padded_frames": 1, "repeated_frames": 1},
    }
    path = tmp_path / "nested/run/inference_inputs/request10/observation.json"
    path.parent.mkdir(parents=True)
    for name in record["images"]:
        Image.new("RGB", (24, 16), (255, 0, 0)).save(path.parent / name)
    path.write_text(json.dumps(record))
    (path.parents[2] / "target.txt").write_text("x=1, y=3, z=4")
    return cfg, pre, post, path, record


def test_image_rgb_resize_and_normalization(sample: tuple) -> None:
    cfg, pre, _, path, record = sample
    prepared = prepare_observation(path, record, cfg, pre)
    image = prepared["observation.images.front"]
    assert image.shape == (1, 2, 3, 8, 12)
    torch.testing.assert_close(image[0, 0, :, 0, 0], torch.tensor([2.0, -2.0, -2.0]))
    torch.testing.assert_close(
        prepared["observation.state"][0], torch.tensor(record["observation.state.normalized"])
    )
    broken = copy.deepcopy(record)
    broken["observation.state.normalized"][0][0] += 1
    with pytest.raises(ValueError, match="cached state"):
        prepare_observation(path, broken, cfg, pre)


def test_current_to_episode_to_base_and_independent_requests(
    sample: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, pre, post, path, record = sample
    # CPU 单测不触碰 CUDA/MPS 随机状态；模型返回已知相对当前 TCP 的动作。
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    resets = []
    normalized = (torch.tensor([0.0, 1, 0, 0, 0, 0, 0.5]) + 2) / 3 - 1
    policy = SimpleNamespace(
        config=cfg,
        reset=lambda: resets.append(True),
        predict_action_chunk=lambda batch: normalized.expand(1, cfg.n_action_steps, 7).clone(),
    )
    first = predict_record(path, record, policy, pre, post, 1000)
    np.testing.assert_allclose(first["tcp_base_m"], [[1, 3, 4]] * 8, atol=1e-6)
    other = copy.deepcopy(record)
    other["observation.state.episode_start_tcp"] = [[0.0] * 6 + [0.2]] * 2
    history = torch.tensor(other["observation.state.episode_start_tcp"])[None]
    other["observation.state.normalized"] = (
        (dual_reference_state(history, [0], [-1])[0] + 2) / 3 - 1
    ).tolist()
    second = predict_record(path, other, policy, pre, post, 1000)
    np.testing.assert_allclose(second["tcp_base_m"], [[0, 2, 3]] * 8, atol=1e-6)
    again = predict_record(path, record, policy, pre, post, 1000)
    assert again["tcp_base_m"] == first["tcp_base_m"]
    assert len(resets) == 3
    with pytest.raises(ValueError, match="finite"):
        positions_in_base(torch.full((8, 7), float("nan")), record["base_from_episode_start_tcp"])


def test_discovery_sorting_and_recursive_groups(sample: tuple) -> None:
    cfg, _, _, path, record = sample
    other = path.parent.parent / "request2"
    other.mkdir()
    for name in record["images"]:
        Image.new("RGB", (10, 10)).save(other / name)
    (other / "observation.json").write_text(json.dumps({**record, "request_id": 2}))
    groups = discover_runs(path.parents[4], cfg)
    assert groups[0]["run"] == "nested/run"
    assert [item["record"]["request_id"] for item in groups[0]["records"]] == [2, 10]


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("target.position.base", [0, 0, 0], "target.txt"),
        ("base_from_current_tcp", np.eye(4).tolist(), "current TCP"),
        ("observation.state.normalized", [[0]], "normalized state"),
        ("images", ["missing.png"] * 2, "missing.png"),
    ],
)
def test_invalid_record_reports_source(sample: tuple, field: str, value: object, match: str) -> None:
    cfg, _, _, path, record = sample
    path.write_text(json.dumps({**record, field: value}))
    with pytest.raises(ValueError, match=match) as error:
        discover_runs(path.parents[4], cfg)
    assert str(path) in str(error.value)


@pytest.mark.viz
@pytest.mark.parametrize("offsets", [[0, 1], [-1, 0]])
@pytest.mark.parametrize("target,closest_step,distance", [([2, 3, 4], 1, 0.0), ([1, 2, 4], 0, 1.0)])
def test_plot_coordinates_and_target_visibility(
    tmp_path: Path,
    offsets: list[int],
    target: list[float],
    closest_step: int,
    distance: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("plotly")
    pytest.importorskip("matplotlib")
    predictions = [
        {
            "episode_id": 1,
            "request_id": request,
            "tcp_base_m": [[1, 2, 3], [2, 3, 4]],
            "target_distance_m": np.linalg.norm(np.asarray([[1, 2, 3], [2, 3, 4]]) - target, axis=1).tolist(),
            "current_base_m": [0, 1, 2],
            "time_offsets": offsets,
        }
        for request in (1, 2)
    ]
    # 第二个请求整体远离目标，用于检测筛选按钮是否混入其他请求的最近点。
    predictions[1]["tcp_base_m"] = [[5, 6, 7], [6, 7, 8]]
    predictions[1]["target_distance_m"] = np.linalg.norm(
        np.asarray(predictions[1]["tcp_base_m"]) - target, axis=1
    ).tolist()
    run = {"run": "sample", "target_base_m": target, "predictions": predictions}
    nearest_prediction, step, minimum = closest_target_point(predictions, target)
    assert nearest_prediction is predictions[0]
    assert step == closest_step
    assert minimum == pytest.approx(distance)
    fig = make_figure(run)
    np.testing.assert_array_equal(
        np.asarray([fig.data[1].x, fig.data[1].y, fig.data[1].z]).T, predictions[0]["tcp_base_m"]
    )
    buttons = fig.layout.updatemenus[0].buttons
    assert list(buttons[0].args[0]["visible"]) == [True, True, True, True, True, True, False]
    assert fig.data[3].visible is True
    assert fig.data[6].visible is False
    assert list(buttons[1].args[0]["visible"]) == [True, True, True, True, False, False, False]
    assert list(buttons[2].args[0]["visible"]) == [True, False, False, False, True, True, True]
    nearest = fig.data[3]
    np.testing.assert_array_equal(
        np.asarray([nearest.x, nearest.y, nearest.z]).T,
        [predictions[0]["tcp_base_m"][closest_step], target],
    )
    assert nearest.text[0] == f"Min distance: {distance:.5f} m"
    assert nearest.line.dash == "dash"
    assert list(fig.data[1].marker.symbol) == [
        "cross" if offset < 0 else "diamond" if offset == 0 else "circle" for offset in offsets
    ]
    assert [row[3] for row in fig.data[1].customdata] == offsets
    from matplotlib.figure import Figure

    savefig = Figure.savefig

    def check_png(figure: Figure, *args: object, **kwargs: object) -> None:
        """保存前检查 PNG 使用同一最近点，且静态文字包含数值和时间偏移。"""
        ax = figure.axes[0]
        label = next(text.get_text() for text in ax.texts if "Min distance" in text.get_text())
        assert f"Min distance: {distance:.5f} m" in label
        assert f"request 1 / sample {closest_step + 1} / offset {offsets[closest_step]}" in label
        segment = ax.lines[-1]
        np.testing.assert_array_equal(
            np.asarray(segment.get_data_3d()).T,
            [predictions[0]["tcp_base_m"][closest_step], target],
        )
        savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_png)
    write_plots(run, tmp_path)
    assert (
        "cdn.plot.ly" not in (tmp_path / "tcp_predictions.html").read_text().split("<script src=")[-1][:100]
    )
    with Image.open(tmp_path / "tcp_predictions.png") as image:
        assert image.size == (1600, 1280)


def test_full_horizon_preserves_history_and_default_slice(
    sample: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """完整模式不再截取；默认模式仍对齐当前时刻，且不改写模型配置。"""
    cfg, pre, post, path, record = sample
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    captured = []

    def conditioning(batch: dict) -> torch.Tensor:
        captured.append(batch["observation.images"].shape)
        return batch["observation.state"].flatten(1)

    def sampling(batch_size: int, *, global_cond: torch.Tensor) -> torch.Tensor:
        assert batch_size == 1 and global_cond.shape == (1, 28)
        # 各采样点具有不同位置，使丢失历史或重复填充末帧必然被发现。
        relative = torch.zeros(1, cfg.horizon, 7)
        relative[0, :, 0] = torch.arange(cfg.horizon) / 100
        return (relative + 2) / 3 - 1

    model = SimpleNamespace(_prepare_global_conditioning=conditioning, conditional_sample=sampling)
    policy = SimpleNamespace(config=cfg, reset=lambda: None, diffusion=model)
    policy.predict_action_chunk = lambda batch: sampling(
        1,
        global_cond=conditioning(
            {**batch, "observation.images": batch["observation.images.front"].unsqueeze(2)}
        ),
    )[:, 1:9]
    full = predict_record(path, record, policy, pre, post, 1000, full_horizon=True)
    default = predict_record(path, record, policy, pre, post, 1000)
    assert full["time_offsets"] == list(range(-1, 15))
    assert default["time_offsets"] == list(range(8))
    assert len(full["tcp_base_m"]) == 16
    assert len(default["tcp_base_m"]) == cfg.n_action_steps == 8
    np.testing.assert_allclose(full["tcp_base_m"][1:9], default["tcp_base_m"], atol=1e-6)
    np.testing.assert_allclose(np.asarray(full["tcp_base_m"])[:, 1], 3 + np.arange(16) / 100, atol=1e-6)
    assert captured == [torch.Size([1, 2, 1, 3, 8, 12])] * 2
    assert full["sequence_mode"] == "full_horizon"


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_full_horizon_switch(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """参数仅影响输出窗口，未传开关时保留默认动作块。"""
    import scripts.eval_rm75b_observations as evaluator

    received = []
    monkeypatch.setattr(evaluator, "evaluate", lambda *args: received.append(args))
    monkeypatch.setattr(
        "sys.argv",
        ["eval", "--config-path", "training.yaml", "--checkpoint", "model"]
        + (["--full-horizon"] if enabled else []),
    )
    evaluator.main()
    assert received[0][-1] is enabled
