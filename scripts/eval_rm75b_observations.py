#!/usr/bin/env python
"""逐次评估适配后的 RM75B 观测，在 base 坐标系绘制 TCP 预测与目标。

示例（在仓库根目录执行）::

    uv run --locked --extra diffusion --extra matplotlib-dep --extra plotly-dep \
        python -m scripts.eval_rm75b_observations \
        --config-path scripts/config/umi/dp_handumi_tcp_dual_reference_train.yaml \
        --checkpoint outputs/train/EXPERIMENT/checkpoints/last/pretrained_model \
        --input outputs/deploy/rm75b_config_adapted

每次请求独立使用完整历史，不在请求间共享动作队列。目标距离仅用于诊断，
动作块最后一步并不代表任务终点。输入只支持 convert_rm75b_observations 的适配格式。
添加 --full-horizon 可保留完整预测窗口；ACT 从当前帧起输出 chunk_size 步，
DP 保留其历史时间偏移，负偏移点不能作为未来执行动作。
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor, resize

from lerobot.export.package import load_policy, load_processors
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.processor.relative_pose_processor import axis_angle_to_matrix
from lerobot.utils.import_utils import (
    _matplotlib_available,
    _plotly_available,
    require_package,
)
from lerobot.utils.random_utils import seeded_context

from .convert_rm75b_observations import (
    act_image_preprocessing,
    center_crop_area,
    load_preprocessing,
    read_json,
    read_target,
    rigid_transform,
)

if TYPE_CHECKING or _matplotlib_available:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
if TYPE_CHECKING or _plotly_available:
    import plotly.graph_objects as go

REPO_ROOT = Path(__file__).resolve().parents[1]
HISTORY_NOTE = "Repeated single frames are padding, not real temporal history."


def prediction_horizon(cfg: Any) -> int:
    """ACT 的块从当前帧开始；DP 的 horizon 保留原历史偏移。"""
    return cfg.chunk_size if isinstance(cfg, ACTConfig) else cfg.horizon


def prediction_history_steps(cfg: Any, full_horizon: bool) -> int:
    """只有 DP 的完整序列包含历史动作，ACT 的观测历史不占用输出步数。"""
    if not full_horizon or isinstance(cfg, ACTConfig):
        return 0
    return cfg.n_obs_steps - 1


def finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    """检查物理量形状和有限性，禁止 NaN 隐藏于图表或误差统计中。"""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name}: expected finite array shaped {shape}")
    return array


def discover_runs(root: Path, cfg: Any) -> list[dict[str, Any]]:
    """递归读取运行记录，验证参考系、历史状态、图片和目标的一致性。"""
    runs: list[dict[str, Any]] = []
    for target_file in sorted(root.rglob("target.txt")):
        run = target_file.parent
        target = read_target(target_file)
        records = []
        anchors: dict[int, np.ndarray] = {}
        identities: set[tuple[int, int]] = set()
        for path in sorted((run / "inference_inputs").glob("*/observation.json")):
            try:
                record = read_json(path)
                identity = (record["episode_id"], record["request_id"])
                if any(type(item) is not int or item < 0 for item in identity) or identity in identities:
                    raise ValueError("episode/request identifiers must be unique nonnegative integers")
                identities.add(identity)
                count = cfg.n_obs_steps
                states = finite_array(record["observation.state.episode_start_tcp"], (count, 7), "raw state")
                width = 14 if getattr(cfg, "use_relative_pose", False) else 7
                finite_array(record["observation.state"], (count, width), "model state")
                finite_array(record["observation.state.normalized"], (count, width), "normalized state")
                if ((states[:, 6] < 0) | (states[:, 6] > 1)).any():
                    raise ValueError("gripper must be in [0, 1]")
                anchor = rigid_transform(record["base_from_episode_start_tcp"], "episode anchor")
                capture = rigid_transform(record["base_from_current_tcp"], "current TCP")
                current = np.eye(4)
                current[:3, :3] = axis_angle_to_matrix(torch.tensor(states[-1, 3:6])).numpy()
                current[:3, 3] = states[-1, :3]
                if not np.allclose(anchor @ current, capture, atol=1e-5, rtol=0):
                    raise ValueError("current TCP disagrees with raw state and episode anchor")
                if identity[0] in anchors and not np.allclose(anchors[identity[0]], anchor, atol=1e-8):
                    raise ValueError("anchor changed within episode")
                anchors[identity[0]] = anchor
                saved_target = finite_array(record["target.position.base"], (3,), "target")
                if not np.allclose(saved_target, target, atol=1e-8, rtol=0):
                    raise ValueError("cached target disagrees with target.txt")
                if len(record["images"]) != count:
                    raise ValueError("image count must equal n_obs_steps")
                for name in record["images"]:
                    image_path = (path.parent / name).resolve(strict=True)
                    if Path(name).is_absolute() or not image_path.is_relative_to(run.resolve()):
                        raise ValueError("images must be relative files inside the run")
                    with Image.open(image_path) as image:
                        image.verify()
                history = record["history"]
                if any(
                    type(history[key]) is not int or not 0 <= history[key] <= count
                    for key in ("padded_frames", "repeated_frames")
                ):
                    raise ValueError("invalid history padding counts")
                records.append({"path": path, "record": record})
            except (KeyError, ValueError, OSError, TypeError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
        if not records:
            raise ValueError(f"{run}: no inference_inputs/*/observation.json")
        records.sort(key=lambda item: (item["record"]["episode_id"], item["record"]["request_id"]))
        runs.append(
            {"run": run.relative_to(root).as_posix(), "target_base_m": target.tolist(), "records": records}
        )
    if not runs:
        raise ValueError(f"{root}: no target.txt found")
    return runs


def prepare_observation(path: Path, record: dict[str, Any], cfg: Any, pre: Any) -> dict[str, Any]:
    """从原始七维历史重建训练输入；绝不把已转换的十四维状态再次送入处理器。"""
    key, feature = next(iter(cfg.image_features.items()))
    images = []
    for name in record["images"]:
        with Image.open(path.parent / name) as image:
            tensor = pil_to_tensor(image.convert("RGB")).float() / 255.0
        if isinstance(cfg, ACTConfig):
            spec = record.get("image_preprocessing")
            if spec != {"method": "center_crop_inter_area", "image_size": list(feature.shape[-2:])}:
                raise ValueError(f"{path}: missing or inconsistent ACT image preprocessing")
            # 保留 uint8 面积插值与训练转换一致，之后再转浮点并归一化。
            rgb = (tensor.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            tensor = (
                torch.from_numpy(center_crop_area(rgb, tuple(feature.shape[-2:]))).permute(2, 0, 1).float()
                / 255
            )
            images.append(tensor)
        else:
            images.append(resize(tensor, list(feature.shape[-2:]), antialias=True))
    raw = {
        "observation.state": torch.tensor(
            record["observation.state.episode_start_tcp"], dtype=torch.float32
        ).unsqueeze(0),
        key: torch.stack(images).unsqueeze(0),
    }
    # 仅单帧 ACT 去除时间维，多帧模型保留转换时的全部历史。
    single_act = isinstance(cfg, ACTConfig) and cfg.n_obs_steps == 1
    if single_act:
        raw = {key: value[:, -1] for key, value in raw.items()}
    prepared = pre(raw)
    expected = torch.tensor(record["observation.state.normalized"], dtype=torch.float32)
    if single_act:
        expected = expected[-1]
    if not torch.allclose(prepared["observation.state"].detach().cpu()[0], expected, atol=1e-5, rtol=1e-5):
        raise ValueError(f"{path}: reconstructed normalization disagrees with cached state")
    return prepared


def positions_in_base(actions: torch.Tensor, anchor: Any) -> np.ndarray:
    """后处理动作已在回合参考系中；这里只应用一次 base_from_episode_start_tcp。"""
    values = actions.detach().cpu().double().numpy()
    if values.ndim != 2 or values.shape[1] != 7 or not np.isfinite(values).all():
        raise ValueError("Expected finite [steps, 7] postprocessed actions")
    transform = rigid_transform(anchor, "base_from_episode_start_tcp")
    return values[:, :3] @ transform[:3, :3].T + transform[:3, 3]


@torch.inference_mode()
def predict_full_horizon(policy: Any, batch: dict[str, Any]) -> torch.Tensor:
    """复用策略的图像编码和扩散采样，保留 generate_actions 截取前的完整序列。

    这里只用于独立请求的离线诊断，不修改训练配置或在线动作队列。
    """
    batch = dict(batch)
    if policy.config.image_features:
        batch["observation.images"] = torch.stack(
            [batch[key] for key in policy.config.image_features], dim=-4
        )
    conditioning = policy.diffusion._prepare_global_conditioning(batch)
    return policy.diffusion.conditional_sample(batch["observation.state"].shape[0], global_cond=conditioning)


@torch.inference_mode()
def predict_record(
    path: Path,
    record: dict[str, Any],
    policy: Any,
    pre: Any,
    post: Any,
    seed: int,
    full_horizon: bool = False,
) -> dict[str, Any]:
    """请求前清空所有缓存，再重建共享参考位姿；固定每次请求的扩散噪声种子。"""
    policy.reset()
    pre.reset()
    post.reset()
    with seeded_context(seed):
        batch = prepare_observation(path, record, policy.config, pre)
        if isinstance(policy.config, ACTConfig):
            normalized = policy.predict_action_chunk(batch)
            if not full_horizon:
                normalized = normalized[:, : policy.config.n_action_steps]
        else:
            normalized = (
                predict_full_horizon(policy, batch) if full_horizon else policy.predict_action_chunk(batch)
            )
        action = post(normalized)[0]
    expected_steps = prediction_horizon(policy.config) if full_horizon else policy.config.n_action_steps
    if action.shape != (expected_steps, 7):
        raise ValueError(f"{path}: unexpected action shape {tuple(action.shape)}")
    xyz = positions_in_base(action, record["base_from_episode_start_tcp"])
    distances = np.linalg.norm(xyz - np.asarray(record["target.position.base"]), axis=1)
    start_offset = -prediction_history_steps(policy.config, full_horizon)
    return {
        "episode_id": record["episode_id"],
        "request_id": record["request_id"],
        "seed": seed,
        "sequence_mode": "full_horizon" if full_horizon else "action_chunk",
        "time_offsets": list(range(start_offset, start_offset + expected_steps)),
        "current_base_m": np.asarray(record["base_from_current_tcp"])[:3, 3].tolist(),
        "actions_episode_start_tcp": action.cpu().tolist(),
        "tcp_base_m": xyz.tolist(),
        "target_distance_m": distances.tolist(),
        "first_distance_m": float(distances[0]),
        "last_distance_m": float(distances[-1]),
        "min_distance_m": float(distances.min()),
        "history": record["history"],
    }


def closest_target_point(predictions: list[dict[str, Any]], target: Any) -> tuple[dict[str, Any], int, float]:
    """查找已绘制预测点中到目标的最短三维距离，包含完整窗口中的历史点。

    不对点间轨迹插值；距离相同时保留先出现的请求和采样点。
    """
    candidates = []
    for prediction in predictions:
        distances = np.linalg.norm(np.asarray(prediction["tcp_base_m"]) - np.asarray(target), axis=1)
        step = int(distances.argmin())
        candidates.append((prediction, step, float(distances[step])))
    return min(candidates, key=lambda item: item[2])


def make_figure(run: dict[str, Any]) -> Any:
    """所有轨迹和筛选按钮共享同一数据；目标轨迹在每个筛选状态均可见。"""
    fig = go.Figure()
    target = run["target_base_m"]
    fig.add_trace(
        go.Scatter3d(
            x=[target[0]],
            y=[target[1]],
            z=[target[2]],
            mode="markers",
            marker={"size": 8, "symbol": "diamond", "color": "red"},
            name="Target",
        )
    )
    overall_closest, _, _ = closest_target_point(run["predictions"], target)
    prediction_traces: list[list[int]] = []
    for prediction in run["predictions"]:
        first_trace = len(fig.data)
        xyz = np.asarray(prediction["tcp_base_m"])
        identity = f"ep {prediction['episode_id']} / request {prediction['request_id']}"
        custom = [
            [
                prediction["request_id"],
                step + 1,
                distance,
                prediction.get("time_offsets", list(range(len(xyz))))[step],
            ]
            for step, distance in enumerate(prediction["target_distance_m"])
        ]
        fig.add_trace(
            go.Scatter3d(
                x=xyz[:, 0],
                y=xyz[:, 1],
                z=xyz[:, 2],
                mode="lines+markers",
                name=identity,
                customdata=custom,
                marker={
                    "symbol": [
                        "cross" if row[3] < 0 else "diamond" if row[3] == 0 else "circle" for row in custom
                    ]
                },
                hovertemplate="request=%{customdata[0]} sample=%{customdata[1]} offset=%{customdata[3]}<br>X=%{x:.5f} Y=%{y:.5f} Z=%{z:.5f} m<br>distance=%{customdata[2]:.5f} m<extra></extra>",
            )
        )
        current = prediction["current_base_m"]
        fig.add_trace(
            go.Scatter3d(
                x=[current[0]],
                y=[current[1]],
                z=[current[2]],
                mode="markers",
                marker={"size": 3, "color": "black"},
                name=f"Current {identity}",
                showlegend=False,
            )
        )
        # 最近点与目标用虚线连接；零距离时仍保留标记和文本。
        _, step, distance = closest_target_point([prediction], target)
        closest = xyz[step]
        segment = np.asarray([closest, target])
        fig.add_trace(
            go.Scatter3d(
                x=segment[:, 0],
                y=segment[:, 1],
                z=segment[:, 2],
                mode="lines+markers+text",
                line={"dash": "dash", "color": "crimson", "width": 3},
                marker={"size": 4, "color": "crimson"},
                text=[f"Min distance: {distance:.5f} m", ""],
                textposition="top center",
                name=f"Closest {identity}",
                showlegend=False,
                # 总览仅显示整组最近点；筛选单次请求后显示该请求的最近点。
                visible=prediction is overall_closest,
                hovertemplate=f"{identity}<br>sample={step + 1}<br>Min distance: {distance:.5f} m<extra></extra>",
            )
        )
        prediction_traces.append(list(range(first_trace, len(fig.data))))
    size = len(fig.data)
    buttons = [
        {
            "label": "All observations",
            "method": "update",
            "args": [{"visible": [trace.visible is not False for trace in fig.data]}],
        }
    ]
    for index, prediction in enumerate(run["predictions"]):
        visible = [item == 0 or item in prediction_traces[index] for item in range(size)]
        buttons.append(
            {
                "label": f"ep {prediction['episode_id']} / request {prediction['request_id']}",
                "method": "update",
                "args": [{"visible": visible}],
            }
        )
    points = np.vstack(
        [
            target,
            *[p["tcp_base_m"] for p in run["predictions"]],
            *[p["current_base_m"] for p in run["predictions"]],
        ]
    )
    ranges = []
    for axis in range(3):
        low, high = points[:, axis].min(), points[:, axis].max()
        margin = max((high - low) * 0.05, 0.005)
        ranges.append([float(low - margin), float(high + margin)])
    fig.update_layout(
        title=f"{run['run']} — base TCP predictions (m)<br>Cross = history; diamond = current prediction; circle = future",
        scene={
            "aspectmode": "data",
            **{
                f"{axis}axis": {"title": f"{axis.upper()} (m)", "range": limits}
                for axis, limits in zip("xyz", ranges, strict=True)
            },
        },
        updatemenus=[{"buttons": buttons, "x": 0, "y": 1.12}],
        margin={"t": 110},
    )
    return fig


def write_plots(run: dict[str, Any], destination: Path) -> None:
    """使用嵌入 JS 的离线 HTML，以及不依赖浏览器或显示器的 Agg PNG。"""
    destination.mkdir(parents=True, exist_ok=True)
    make_figure(run).write_html(destination / "tcp_predictions.html", include_plotlyjs=True)
    figure = Figure(figsize=(10, 8))
    FigureCanvasAgg(figure)
    ax = figure.add_subplot(projection="3d")
    all_points = [run["target_base_m"]]
    for prediction in run["predictions"]:
        xyz = np.asarray(prediction["tcp_base_m"])
        ax.plot(*xyz.T, marker=".", alpha=0.65)
        historical = np.asarray(prediction.get("time_offsets", list(range(len(xyz))))) < 0
        if historical.any():
            ax.scatter(*xyz[historical].T, c="orange", marker="x", s=35)
        ax.scatter(*prediction["current_base_m"], c="black", s=8)
        all_points.extend(xyz.tolist())
        all_points.append(prediction["current_base_m"])
    # PNG 汇总全部请求，只标整组最近点，避免多条文字覆盖轨迹。
    prediction, step, distance = closest_target_point(run["predictions"], run["target_base_m"])
    closest = prediction["tcp_base_m"][step]
    segment = np.asarray([closest, run["target_base_m"]])
    ax.plot(*segment.T, color="crimson", linestyle="--", linewidth=1.5, label="Closest to target")
    ax.scatter(*closest, c="crimson", marker="D", s=45)
    offset = prediction.get("time_offsets", list(range(len(prediction["tcp_base_m"]))))[step]
    ax.text2D(
        0.02,
        0.98,
        f"Min distance: {distance:.5f} m\n"
        f"ep {prediction['episode_id']} / request {prediction['request_id']} / sample {step + 1} / offset {offset}",
        transform=ax.transAxes,
        va="top",
        color="crimson",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    ax.scatter(*run["target_base_m"], c="red", marker="*", s=180, label="Target")
    ax.set(
        xlabel="X (m)",
        ylabel="Y (m)",
        zlabel="Z (m)",
        title=f"{run['run']}\nBase TCP predictions; black = observed TCP; orange x = history",
    )
    # 三个方向使用相同的米/长度比例，避免视觉上夸大某个方向的偏差。
    points = np.asarray(all_points)
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    radius = max(float(np.ptp(points, axis=0).max()) * 0.55, 0.005)
    for setter, midpoint in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center, strict=True):
        setter(midpoint - radius, midpoint + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.legend()
    figure.savefig(destination / "tcp_predictions.png", dpi=160)
    figure.clear()


def evaluate(
    input_dir: Path,
    config_path: Path,
    checkpoint: Path,
    output_dir: Path,
    device: str = "cuda:0",
    seed: int = 1000,
    full_horizon: bool = False,
) -> dict[str, Any]:
    """先验证输入及输出位置，再加载模型；所有结果写入独立目录。"""
    require_package("matplotlib", extra="matplotlib-dep")
    require_package("plotly", extra="plotly-dep")
    input_dir, config_path, checkpoint = (
        p.expanduser().resolve(strict=True) for p in (input_dir, config_path, checkpoint)
    )
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    if output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise ValueError("Input and output must not contain one another")
    cfg, _ = load_preprocessing(checkpoint, config_path)
    training = yaml.safe_load(config_path.read_text(encoding="utf-8"))["policy"]
    saved = read_json(checkpoint / "config.json")
    fields = (
        ("chunk_size", "n_action_steps")
        if isinstance(cfg, ACTConfig)
        else ("horizon", "n_action_steps", "down_dims")
    )
    for field in fields:
        if field in training and training[field] != saved[field]:
            raise ValueError(f"Training YAML and checkpoint disagree on {field}")
    runs = discover_runs(input_dir, cfg)
    if isinstance(cfg, ACTConfig):
        spec = act_image_preprocessing(config_path, cfg)
        for run in runs:
            for item in run["records"]:
                if item["record"].get("image_preprocessing") != spec:
                    raise ValueError("Converted ACT image preprocessing disagrees with training metadata")
    policy = load_policy(checkpoint, device)
    pre, post = load_processors(checkpoint, policy.config, device)
    results = []
    for run in runs:
        predictions = []
        for item in run["records"]:
            path = item["path"]
            try:
                prediction = predict_record(path, item["record"], policy, pre, post, seed, full_horizon)
            except Exception as exc:
                raise RuntimeError(f"{path}: inference failed: {exc}") from exc
            prediction["source"] = path.relative_to(input_dir).as_posix()
            predictions.append(prediction)
            print(f"{run['run']}: {len(predictions)}/{len(run['records'])}", flush=True)
        results.append({"run": run["run"], "target_base_m": run["target_base_m"], "predictions": predictions})
    summary: dict[str, Any] = {
        "input": str(input_dir),
        "config_path": str(config_path),
        "checkpoint": str(checkpoint),
        "device": device,
        "seed": seed,
        "coordinate_frame": "robot_base",
        "position_unit": "m",
        "n_action_steps": policy.config.n_action_steps,
        "sequence_mode": "full_horizon" if full_horizon else "action_chunk",
        "predicted_steps_per_observation": prediction_horizon(policy.config)
        if full_horizon
        else policy.config.n_action_steps,
        "history_steps_per_observation": prediction_history_steps(policy.config, full_horizon),
        "sequence_note": (
            "ACT full chunk starts at the current observation (offset 0)."
            if isinstance(policy.config, ACTConfig)
            else "Full horizon includes historical samples; negative time offsets are not future executable actions."
        )
        if full_horizon
        else "Action chunk starts at the current observation (offset 0).",
        "history_note": HISTORY_NOTE,
        "runs": [],
    }
    for run in results:
        predictions = run["predictions"]
        summary["runs"].append(
            {
                "run": run["run"],
                "observations": len(predictions),
                "predicted_points": sum(len(p["tcp_base_m"]) for p in predictions),
                "padded_observations": sum(p["history"]["padded_frames"] > 0 for p in predictions),
                **{
                    f"mean_{key}": float(np.mean([p[key] for p in predictions]))
                    for key in ("first_distance_m", "last_distance_m", "min_distance_m")
                },
            }
        )
    for key in ("observations", "predicted_points", "padded_observations"):
        summary[key] = sum(run[key] for run in summary["runs"])
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("predictions.json", {"metadata": summary, "runs": results}),
        ("summary.json", summary),
    ):
        (output_dir / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    for run in results:
        write_plots(run, output_dir / run["run"])
    print(
        f"Output: {output_dir}\n{summary['observations']} observations, {summary['predicted_points']} TCP points; {summary['padded_observations']} padded observations",
        flush=True,
    )
    return summary


def main() -> None:
    """解析显式模型路径，默认输出目录时间使用上海时区。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "outputs/deploy/rm75b_config_adapted")
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT
        / "outputs/eval"
        / f"rm75b_tcp_{datetime.now(ZoneInfo('Asia/Shanghai')):%Y%m%d_%H%M%S_%f}",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--full-horizon",
        action="store_true",
        help="绘制完整预测窗口；ACT 为 chunk_size，DP 为含历史的 horizon；默认绘制 n_action_steps",
    )
    args = parser.parse_args()
    evaluate(
        args.input,
        args.config_path,
        args.checkpoint,
        args.output_dir,
        args.device,
        args.seed,
        args.full_horizon,
    )


if __name__ == "__main__":
    main()
