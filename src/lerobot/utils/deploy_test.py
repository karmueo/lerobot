"""离线回放 RM75B 的固定观测，衡量预测 TCP 到 base 坐标系抓取目标的距离。"""

import json
import re
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from PIL import Image

from lerobot.configs.deploy_test import DeployTestConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.optim.ema import EMA
from lerobot.processor import PolicyProcessorPipeline

from .constants import ACTION, OBS_STATE
from .io_utils import write_json
from .random_utils import seeded_context

if TYPE_CHECKING:
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy


@dataclass(frozen=True)
class ReplayObservation:
    """启动时固定的单次观测；图像按需读取，避免缓存全部 1080p 浮点输入。"""

    sample_id: str
    episode_id: int
    request_id: int
    image: Path
    state: np.ndarray
    anchor: np.ndarray
    capture_tcp: np.ndarray
    # 真实历史窗口按时间升序保存图像；空元组兼容原有单帧串行记录。
    images: tuple[Path, ...] = ()


@dataclass(frozen=True)
class ReplayRun:
    """同一次实机执行共享目标和推理参数，观测按请求编号排序。"""

    run_id: str
    target: np.ndarray
    num_inference_steps: int
    n_action_steps: int
    seed: int
    observations: tuple[ReplayObservation, ...]


def should_run_deploy_test(config: DeployTestConfig, step: int, total_steps: int) -> bool:
    """周期与最终步共用一次触发判断，不在初始零步运行。"""
    return config.enable and step > 0 and (step % config.test_steps == 0 or step == total_steps)


def _read_mapping(path: Path) -> dict[str, Any]:
    """读取部署 JSON，错误信息保留具体文件名便于排查。"""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("JSON 顶层必须是对象")
        return value
    except (OSError, ValueError) as error:
        raise ValueError(f"deploy_test 无法读取 {path}: {error}") from error


def _finite_array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    """仅接受尺寸正确的有限物理数值，拒绝 NaN/Inf。"""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"deploy_test {label} 必须是有限的 {shape} 数组")
    return array


def _transform(value: Any, label: str) -> np.ndarray:
    """验证齐次刚体变换，防止无效锚点产生看似合理的距离。"""
    matrix = _finite_array(value, (4, 4), label)
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
    ):
        raise ValueError(f"deploy_test {label} 不是有效的刚体变换")
    return matrix


def _read_target(path: Path) -> np.ndarray:
    """解析 target.txt 中以米表示的 x/y/z，允许逗号、空白和科学计数法。"""
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    pattern = rf"([xyz])\s*=\s*({number})"
    content = path.read_text(encoding="utf-8")
    pairs = re.findall(pattern, content)
    remainder = re.sub(pattern, "", content).strip(" ,\t\r\n")
    if len(pairs) != 3 or {key for key, _ in pairs} != {"x", "y", "z"} or remainder:
        raise ValueError(f"deploy_test {path} 必须包含且仅包含 x、y、z 三个坐标")
    values = {key: float(value) for key, value in pairs}
    return _finite_array([values[key] for key in "xyz"], (3,), str(path))


def action_distances(
    actions: np.ndarray, observation: ReplayObservation, target: np.ndarray
) -> dict[str, Any]:
    """所有动作共用记录的 anchor；动作是参考系内的绝对位姿，不能逐步累计。"""
    if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 7:
        raise ValueError("deploy_test 后处理动作必须为非空 [执行步数, 7]")
    if not np.isfinite(actions).all():
        raise ValueError("deploy_test 后处理动作包含非有限值")
    base_xyz = actions[:, :3] @ observation.anchor[:3, :3].T + observation.anchor[:3, 3]
    current_distance = float(np.linalg.norm(observation.capture_tcp[:3, 3] - target))
    distances = np.linalg.norm(base_xyz - target, axis=1)
    progress = current_distance - float(distances[-1])
    return {
        "actions": actions.tolist(),
        "tcp_base_xyz": base_xyz.tolist(),
        "current_tcp_base_xyz": observation.capture_tcp[:3, 3].tolist(),
        "current_distance_m": current_distance,
        "distances_m": distances.tolist(),
        "endpoint_distance_m": float(distances[-1]),
        "progress_m": progress,
        "approaching": progress > 0,
        "approaching_per_step": (distances < current_distance).tolist(),
    }


def summarize_predictions(predictions: list[dict[str, Any]]) -> dict[str, float | int]:
    """按观测等权聚合，不让观测较少的实机执行获得更高权重。"""
    if not predictions:
        raise ValueError("deploy_test 没有可汇总的观测")
    return {
        "count": len(predictions),
        "endpoint_distance_m": float(np.mean([item["endpoint_distance_m"] for item in predictions])),
        "progress_m": float(np.mean([item["progress_m"] for item in predictions])),
        "approach_ratio": float(np.mean([item["approaching"] for item in predictions])),
    }


class DeploymentReplay:
    """固定部署测试样本，复用当前训练权重和处理器，不加载历史部署模型。"""

    def __init__(self, root: Path, policy_config: PreTrainedConfig) -> None:
        """训练开始前完整检查观测、图像及推理参数，关闭时由调用方避免创建。"""
        DeployTestConfig(enable=True).validate_policy(policy_config, is_sharded=False)
        inputs, outputs = policy_config.input_features or {}, policy_config.output_features or {}
        cameras = list(policy_config.image_features)
        if (
            len(cameras) != 1
            or set(inputs) != {OBS_STATE, *cameras}
            or tuple(inputs[OBS_STATE].shape) != (7,)
            or set(outputs) != {ACTION}
            or tuple(outputs[ACTION].shape) != (7,)
        ):
            raise ValueError("deploy_test 需要单相机、7 维 observation.state 和 7 维 action")
        self.root = root.expanduser().resolve(strict=True)
        self.camera_key = cameras[0]
        image_shape = tuple(inputs[self.camera_key].shape)
        if len(image_shape) != 3 or image_shape[0] != 3:
            raise ValueError("deploy_test 相机特征必须为 RGB [3, H, W]")
        directories = (
            [self.root]
            if (self.root / "manifest.json").is_file()
            else sorted(
                path for path in self.root.iterdir() if path.is_dir() and not path.name.startswith(".")
            )
        )
        if not directories:
            raise ValueError(f"deploy_test 没有找到实机执行目录: {self.root}")
        config = cast("DiffusionConfig", policy_config)
        self.runs = tuple(self._load_run(path, config, image_shape) for path in directories)

    @staticmethod
    def _load_run(path: Path, config: "DiffusionConfig", image_shape: tuple[int, ...]) -> ReplayRun:
        """读取完整 episode_start_tcp 观测；历史模式必须保存完整窗口。"""
        frames = 1 if config.serial_observation else config.n_obs_steps
        manifest = _read_mapping(path / "manifest.json")
        target = _read_target(path / "target.txt")
        try:
            policy = manifest["policy"]
            steps = policy["num_inference_steps"]
            actions = policy["n_action_steps"]
            seed = manifest["config"]["policy"]["seed"]
            if (
                policy["pose_reference"] != "episode_start_tcp"
                or policy["captured_frames"] != frames
                or policy["n_obs_steps"] != config.n_obs_steps
                or actions != config.n_action_steps
                or policy["scheduler"] != config.noise_scheduler_type
                or type(steps) is not int
                or not 0 < steps <= config.num_train_timesteps
                or type(seed) is not int
                or not 0 <= seed < 2**32
            ):
                raise ValueError("部署推理参数与当前策略不兼容")
            files = sorted((path / "inference_inputs").glob("*/observation.json"))
            sample_directories = [entry for entry in (path / "inference_inputs").iterdir() if entry.is_dir()]
            if not files or len(files) != len(sample_directories):
                raise ValueError("inference_inputs 为空或部分样本缺少 observation.json")
            observations = []
            for file in files:
                value = _read_mapping(file)
                if (
                    value["pose_reference"] != "episode_start_tcp"
                    or value["captured_frames"] != frames
                    or len(value["images"]) != frames
                    or type(value["episode_id"]) is not int
                    or type(value["request_id"]) is not int
                ):
                    raise ValueError(f"不兼容的观测窗口: {file}")
                image_paths = []
                for image_name in value["images"]:
                    if not isinstance(image_name, str) or Path(image_name).name != image_name:
                        raise ValueError(f"无效图像文件名: {file}")
                    image_path = file.parent / image_name
                    with Image.open(image_path) as image:
                        image.load()
                        if image.size != (image_shape[2], image_shape[1]):
                            raise ValueError(f"图像尺寸与策略输入不一致: {image_path}")
                    image_paths.append(image_path)
                states = _finite_array(value["states"], (frames, 7), f"{file}: states")
                observations.append(
                    ReplayObservation(
                        sample_id=file.parent.name,
                        episode_id=value["episode_id"],
                        request_id=value["request_id"],
                        image=image_paths[-1],
                        state=states[0] if config.serial_observation else states,
                        images=tuple(image_paths),
                        anchor=_transform(value["anchor"], f"{file}: anchor"),
                        capture_tcp=_transform(value["capture_tcp"], f"{file}: capture_tcp"),
                    )
                )
            observations.sort(key=lambda item: (item.episode_id, item.request_id))
            identifiers = {(item.episode_id, item.request_id) for item in observations}
            if len(identifiers) != len(observations):
                raise ValueError("存在重复的 episode_id/request_id")
        except (KeyError, TypeError, OSError, ValueError) as error:
            raise ValueError(f"deploy_test 无效执行记录 {path}: {error}") from error
        return ReplayRun(path.name, target, steps, actions, seed, tuple(observations))

    @torch.no_grad()
    def evaluate(
        self,
        policy: "DiffusionPolicy",
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        output_dir: Path,
        step: int,
        *,
        ema: EMA | None = None,
    ) -> dict[str, float | int]:
        """分别测试普通和 EMA 权重；任何退出路径均恢复训练状态。"""
        destination = output_dir / "deploy_test" / f"step_{step:06d}"
        if destination.resolve().is_relative_to(self.root) or self.root.is_relative_to(destination.resolve()):
            raise ValueError("deploy_test 输出目录不能与测试数据重叠")
        modes = [(module, module.training) for module in policy.modules()]
        queues = policy._queues
        scheduler = policy.diffusion.noise_scheduler
        inference_steps = policy.diffusion.num_inference_steps
        # 必须一起复制，以保持 AbsolutePoseProcessorStep 与对应预处理锚点的共享关系。
        pre, post = deepcopy((preprocessor, postprocessor))
        summaries: dict[str, Any] = {}
        predictions: dict[str, Any] = {}
        metrics: dict[str, float | int] = {}
        try:
            policy.eval()
            policy.diffusion.noise_scheduler = deepcopy(scheduler)
            for weight_kind in ("live", "ema") if ema is not None else ("live",):
                weights = ema.average_parameters(policy) if weight_kind == "ema" and ema else nullcontext()
                all_predictions: list[dict[str, Any]] = []
                per_run = {}
                with weights:
                    for run in self.runs:
                        policy.diffusion.num_inference_steps = run.num_inference_steps
                        run_predictions = []
                        # 每个执行目录固定噪声序列；同一观测在不同权重和训练周期使用相同噪声。
                        with seeded_context(run.seed):
                            for observation in run.observations:
                                policy.reset()
                                pre.reset()
                                post.reset()
                                images = []
                                for image_path in observation.images or (observation.image,):
                                    with Image.open(image_path) as image:
                                        pixels = np.array(image.convert("RGB"), copy=True)
                                    images.append(torch.from_numpy(pixels).permute(2, 0, 1).float() / 255)
                                state = torch.tensor(observation.state, dtype=torch.float32)
                                # 显式增加 batch 维，避免将时间维误识别为批大小。
                                batch = {
                                    OBS_STATE: state.unsqueeze(0) if state.ndim == 2 else state,
                                    self.camera_key: torch.stack(images).unsqueeze(0)
                                    if state.ndim == 2
                                    else images[0],
                                }
                                actions = post(policy.predict_action_chunk(pre(batch))).detach().cpu().numpy()
                                if actions.shape != (1, run.n_action_steps, 7):
                                    raise ValueError(f"deploy_test 动作尺寸错误: {actions.shape}")
                                result = action_distances(actions[0], observation, run.target)
                                result.update(
                                    run_id=run.run_id,
                                    sample_id=observation.sample_id,
                                    episode_id=observation.episode_id,
                                    request_id=observation.request_id,
                                    target_base_xyz=run.target.tolist(),
                                    seed=run.seed,
                                    num_inference_steps=run.num_inference_steps,
                                )
                                run_predictions.append(result)
                        per_run[run.run_id] = summarize_predictions(run_predictions)
                        all_predictions.extend(run_predictions)
                summary = {"overall": summarize_predictions(all_predictions), **per_run}
                summaries[weight_kind] = summary
                predictions[weight_kind] = all_predictions
                for group, values in summary.items():
                    metrics.update(
                        {f"deploy_test/{weight_kind}/{group}/{key}": value for key, value in values.items()}
                    )
        finally:
            policy._queues = queues
            policy.diffusion.noise_scheduler = scheduler
            policy.diffusion.num_inference_steps = inference_steps
            for module, was_training in modes:
                module.training = was_training
        # 先完成两套权重再写报告，失败的推理不会留下貌似完整的汇总。
        write_json(
            {"step": step, "test_data": str(self.root), "weights": summaries}, destination / "summary.json"
        )
        write_json({"step": step, "weights": predictions}, destination / "predictions.json")
        return metrics
