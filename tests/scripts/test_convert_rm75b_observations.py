# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""验证实机双参考系转换的旋转方向、目标坐标、归一化和历史边界。"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import save_file

from lerobot.processor.relative_pose_processor import axis_angle_to_matrix
from scripts.convert_rm75b_observations import convert_runs, main, read_target, write_json


def make_checkpoint(root: Path, *, n_obs_steps: int = 2, relative: bool = True, serial: bool = False) -> Path:
    """构造匹配的 YAML 与检查点，使用非对称范围检查归一化。"""
    width = 14 if relative else 7
    policy = {
        "type": "diffusion",
        "n_obs_steps": n_obs_steps,
        "use_relative_pose": relative,
        "serial_observation": serial,
        "device": "cpu",
    }
    write_json(
        root / "config.json",
        {
            **policy,
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [7]},
                "observation.images.front": {"type": "VISUAL", "shape": [3, 134, 240]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        },
    )
    write_json(
        root / "policy_preprocessor.json",
        {
            "steps": (
                [
                    {
                        "registry_name": "diffusion_observation_processor",
                        "config": {
                            "image_keys": ["observation.images.front"],
                            "resize_shape": None,
                            "serial_observation": True,
                            "n_obs_steps": n_obs_steps,
                        },
                    }
                ]
                if serial
                else []
            )
            + (
                [
                    {
                        "registry_name": "relative_pose_processor",
                        "config": {
                            "format_version": 2,
                            "enabled": True,
                            "state_pose_starts": [0],
                            "n_obs_steps": n_obs_steps,
                            "serial_observation": serial,
                        },
                    },
                ]
                if relative
                else []
            )
            + [
                {
                    "registry_name": "normalizer_processor",
                    "config": {
                        "features": {"observation.state": {"type": "STATE", "shape": [width]}},
                        "norm_map": {"STATE": "MIN_MAX", "VISUAL": "MEAN_STD", "ACTION": "MIN_MAX"},
                    },
                    "state_file": "stats.safetensors",
                },
            ]
        },
    )
    save_file(
        {
            "observation.state.min": torch.full((width,), -2.0),
            "observation.state.max": torch.full((width,), 4.0),
        },
        root / "stats.safetensors",
    )
    (root / "training.yaml").write_text(yaml.safe_dump({"policy": policy}), encoding="utf-8")
    return root


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    """为已有几何与目录测试提供双参考系检查点。"""
    return make_checkpoint(tmp_path / "checkpoint")


def make_run(root: Path, name: str, states: list[list[float]]) -> tuple[Path, dict[str, Any]]:
    """使用绕 Z 的 base 锚点和绕 X 的 TCP 姿态，检测旋转乘法次序错误。"""
    run = root / name
    source = run / "inference_inputs/episode_000001_request_000001/observation.json"
    anchor = np.eye(4)
    anchor[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    anchor[:3, 3] = [1, 2, 3]
    current = np.eye(4)
    current[:3, :3] = axis_angle_to_matrix(torch.tensor(states[-1][3:6], dtype=torch.float64)).numpy()
    current[:3, 3] = states[-1][:3]
    raw = {
        "episode_id": 1,
        "request_id": 1,
        "states": states,
        "anchor": anchor.tolist(),
        "capture_tcp": (anchor @ current).tolist(),
        "timestamps": list(range(len(states))),
        "frame_ids": list(range(len(states))),
        "images": [f"{i:02}.jpg" for i in range(len(states))],
    }
    write_json(source, raw)
    for index, image in enumerate(raw["images"]):
        (source.parent / image).write_bytes(f"original frame {index}".encode())
    (run / "target.txt").write_text("x=1, y=3, z=4", encoding="utf-8")
    return source, raw


def test_real_history_geometry_and_normalization(tmp_path: Path, checkpoint: Path) -> None:
    """手算非交换旋转和目标点，确认完整历史无需补齐且当前相对位姿精确为零。"""
    root, output = tmp_path / "runs", tmp_path / "out"
    _, raw = make_run(root, "nested/run", [[0, 0, 0, 0, 0, 0, 0.9], [1, 0, 0, np.pi / 2, 0, 0, 0.2]])
    summary = convert_runs(
        root, output, checkpoint, config_path=checkpoint / "training.yaml", require_history=True
    )
    record = json.loads((output / summary["files"][0]).read_text())
    state = np.asarray(record["observation.state"])
    assert state.shape == (2, 14)
    np.testing.assert_allclose(state[:, :7], raw["states"], atol=1e-6)
    np.testing.assert_allclose(state[0, 7:10], [-1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(state[0, 10:13], [-np.pi / 2, 0, 0], atol=1e-6)
    np.testing.assert_array_equal(state[1, 7:13], 0)
    np.testing.assert_allclose(state[:, 13], [0.9, 0.2], atol=1e-6)
    np.testing.assert_allclose(record["observation.state.normalized"], (state + 2) / 3 - 1, atol=1e-6)
    np.testing.assert_allclose(record["target.position.episode_start_tcp"], [1, 0, 1])
    np.testing.assert_allclose(record["target.position.current_tcp"], [0, 1, 0], atol=1e-6)
    assert summary["padded_observations"] == 0


def test_single_frame_padding_is_per_request(tmp_path: Path, checkpoint: Path) -> None:
    """跨运行目录不共享历史；单帧不足会显式标记，严格模式不产生输出。"""
    root = tmp_path / "runs"
    make_run(root, "a", [[0, 0, 0, 0, 0, 0, 1]])
    make_run(root, "b", [[1, 0, 0, 0, 0, 0, 0]])
    with pytest.raises(ValueError, match="missing real history"):
        convert_runs(
            root,
            tmp_path / "strict",
            checkpoint,
            config_path=checkpoint / "training.yaml",
            require_history=True,
        )
    assert not (tmp_path / "strict").exists()
    summary = convert_runs(root, tmp_path / "out", checkpoint, config_path=checkpoint / "training.yaml")
    assert summary["observations"] == summary["padded_observations"] == 2
    for file in summary["files"]:
        record = json.loads((tmp_path / "out" / file).read_text())
        np.testing.assert_array_equal(record["observation.state"][0], record["observation.state"][1])
        assert record["history"]["padded_frames"] == 1
        assert record["images"] == ["model_inputs/00.jpg", "model_inputs/01.jpg"]
        assert record["image_sources"] == ["00.jpg", "00.jpg"]
    with pytest.raises(FileExistsError):
        convert_runs(root, tmp_path / "out", checkpoint, config_path=checkpoint / "training.yaml")


def test_inconsistent_frame_rejected(tmp_path: Path, checkpoint: Path) -> None:
    """base 下状态不能被误当成回合参考状态再次转换。"""
    root = tmp_path / "runs"
    source, raw = make_run(root, "a", [[0, 0, 0, 0, 0, 0, 1]])
    raw["states"][0][0] = 99
    source.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="saved episode anchor"):
        convert_runs(root, tmp_path / "out", checkpoint, config_path=checkpoint / "training.yaml")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("single_run", [False, True])
def test_preserved_layout_and_portable_images(tmp_path: Path, checkpoint: Path, single_run: bool) -> None:
    """保留原始目录和文件字节；移动输出、移走源目录后相对图像引用仍可读取。"""
    root, output = tmp_path / "runs", tmp_path / "out"
    source, raw = make_run(root, "nested/run", [[0, 0, 0, 0, 0, 0, 1]])
    run = source.parent.parent.parent
    target_bytes = b"x=1.000, y=3, z=4\r\n"
    (run / "target.txt").write_bytes(target_bytes)
    image_bytes = (source.parent / raw["images"][0]).read_bytes()
    # 非图像附件、额外 JSON 和空目录也必须随 inference_inputs 完整复制。
    attachment = source.parent / "attachments/sensor.bin"
    attachment.parent.mkdir()
    attachment.write_bytes(b"\x00\xff\x01")
    (attachment.parent / "observation.json").write_bytes(b'{"attachment":true}\n')
    (run / "inference_inputs/empty").mkdir()
    input_root = run if single_run else root
    summary = convert_runs(input_root, output, checkpoint, config_path=checkpoint / "training.yaml")
    relative_run = run.relative_to(input_root)
    expected_json = source.relative_to(input_root)
    assert summary["files"] == [str(expected_json)]
    assert expected_json.parts[-3] == "inference_inputs"
    assert (output / relative_run / "target.txt").read_bytes() == target_bytes
    assert (output / relative_run / "inference_inputs/empty").is_dir()
    assert (output / attachment.relative_to(input_root)).read_bytes() == attachment.read_bytes()
    assert (output / attachment.parent.relative_to(input_root) / "observation.json").read_bytes() == (
        attachment.parent / "observation.json"
    ).read_bytes()
    assert json.loads((output / "conversion.json").read_text()) == summary
    moved = tmp_path / "moved"
    output.rename(moved)
    root.rename(tmp_path / "source_unavailable")
    converted_path = moved / expected_json
    record = json.loads(converted_path.read_text())
    assert record["images"] == ["model_inputs/00.jpg", "model_inputs/01.jpg"]
    for image in record["images"]:
        assert not Path(image).is_absolute()
        assert (converted_path.parent / image).read_bytes() == image_bytes
    assert (moved / relative_run / "target.txt").read_bytes() == target_bytes
    np.testing.assert_array_equal(record["observation.state"][0], record["observation.state"][1])


@pytest.mark.parametrize("n_obs_steps", [1, 2, 3])
@pytest.mark.parametrize("relative", [False, True])
def test_configured_window_and_state_width(tmp_path: Path, n_obs_steps: int, relative: bool) -> None:
    """单图生成 N 个独立时序文件，按配置输出七维或十四维状态及相应统计量。"""
    checkpoint = make_checkpoint(tmp_path / "checkpoint", n_obs_steps=n_obs_steps, relative=relative)
    config_path = checkpoint / "training.yaml"
    # 省略串行字段，核验通过配置类补全默认值，而非写死脚本默认值。
    training = yaml.safe_load(config_path.read_text())
    del training["policy"]["serial_observation"]
    config_path.write_text(yaml.safe_dump(training))
    root, output = tmp_path / "runs", tmp_path / "out"
    source, raw = make_run(root, "run", [[0.1, 0.2, 0.3, 0.4, 0, 0, 0.5]])
    summary = convert_runs(root, output, checkpoint, config_path=config_path)
    path = output / summary["files"][0]
    record = json.loads(path.read_text())
    width = 14 if relative else 7
    assert summary["state_shape"] == [n_obs_steps, width]
    assert len(summary["state_names"]) == width
    assert summary["config_path"] == str(config_path)
    assert summary["effective_policy"]["n_obs_steps"] == n_obs_steps
    assert len(list((path.parent / "model_inputs").iterdir())) == n_obs_steps
    assert len(set(record["images"])) == n_obs_steps
    assert record["history"]["source_indices"] == [0] * n_obs_steps
    assert record["history"]["time_offsets"] == list(range(1 - n_obs_steps, 1))
    assert record["history"]["padded_frames"] == n_obs_steps - 1
    assert record["timestamps"] == [raw["timestamps"][0]] * n_obs_steps
    assert record["frame_ids"] == [raw["frame_ids"][0]] * n_obs_steps
    assert record["image_sources"] == ["00.jpg"] * n_obs_steps
    for image in record["images"]:
        assert (path.parent / image).read_bytes() == (source.parent / "00.jpg").read_bytes()
    state = np.asarray(record["observation.state"])
    assert state.shape == (n_obs_steps, width)
    np.testing.assert_allclose(state[:, :7], np.repeat(raw["states"], n_obs_steps, axis=0), atol=1e-6)
    np.testing.assert_allclose(record["observation.state.normalized"], (state + 2) / 3 - 1, atol=1e-6)


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("serial,count", [(False, 4), (True, 4), (True, 1)])
def test_history_selection_and_serial_repeat(
    tmp_path: Path, relative: bool, serial: bool, count: int
) -> None:
    """真实历史截取最近两帧；串行模式重复当前帧，严格模式不拒绝配置要求的重复。"""
    checkpoint = make_checkpoint(tmp_path / "checkpoint", relative=relative, serial=serial)
    root, output = tmp_path / "runs", tmp_path / "out"
    states = [[i * 0.1, 0, 0, 0, i * 0.1, 0, 1 - i * 0.1] for i in range(count)]
    source, raw = make_run(root, "run", states)
    summary = convert_runs(
        root, output, checkpoint, config_path=checkpoint / "training.yaml", require_history=True
    )
    path = output / summary["files"][0]
    record = json.loads(path.read_text())
    indices = [count - 1] * 2 if serial else [count - 2, count - 1]
    assert record["history"]["source_indices"] == indices
    assert record["history"]["padded_frames"] == 0
    assert record["history"]["repeated_frames"] == int(serial)
    assert record["timestamps"] == [raw["timestamps"][index] for index in indices]
    assert record["frame_ids"] == [raw["frame_ids"][index] for index in indices]
    np.testing.assert_allclose(
        record["observation.state.episode_start_tcp"], np.asarray(states)[indices], atol=1e-6
    )
    if relative and serial:
        np.testing.assert_array_equal(np.asarray(record["observation.state"])[:, 7:13], 0)
    for image, index in zip(record["images"], indices, strict=True):
        assert (path.parent / image).read_bytes() == (source.parent / raw["images"][index]).read_bytes()


@pytest.mark.parametrize(
    "field,value",
    [
        ("n_obs_steps", 3),
        ("serial_observation", True),
        ("use_relative_pose", False),
        ("normalization_mapping", {"STATE": "MEAN_STD", "VISUAL": "MEAN_STD", "ACTION": "MIN_MAX"}),
        ("type", "act"),
    ],
)
def test_yaml_checkpoint_mismatch_before_writing(
    tmp_path: Path, checkpoint: Path, field: str, value: Any
) -> None:
    """训练配置与检查点冲突时立即失败，不生成半份输出。"""
    config_path = checkpoint / "training.yaml"
    training = yaml.safe_load(config_path.read_text())
    training["policy"][field] = value
    config_path.write_text(yaml.safe_dump(training))
    root, output = tmp_path / "runs", tmp_path / "out"
    make_run(root, "run", [[0, 0, 0, 0, 0, 0, 1]])
    with pytest.raises(ValueError, match="disagree|only diffusion"):
        convert_runs(root, output, checkpoint, config_path=config_path)
    assert not output.exists()


@pytest.mark.parametrize("field,value", [("format_version", 1), ("n_obs_steps", 3), ("enabled", False)])
def test_stale_relative_processor_rejected(tmp_path: Path, checkpoint: Path, field: str, value: Any) -> None:
    """检查点处理器不能与模型布局或窗口参数脱节。"""
    pipeline_path = checkpoint / "policy_preprocessor.json"
    pipeline = json.loads(pipeline_path.read_text())
    pipeline["steps"][0]["config"][field] = value
    pipeline_path.write_text(json.dumps(pipeline))
    root, output = tmp_path / "runs", tmp_path / "out"
    make_run(root, "run", [[0, 0, 0, 0, 0, 0, 1]])
    with pytest.raises(ValueError, match="relative_pose_processor"):
        convert_runs(root, output, checkpoint, config_path=checkpoint / "training.yaml")
    assert not output.exists()


def test_wrong_statistics_dimension_rejected(tmp_path: Path, checkpoint: Path) -> None:
    """十四维输入不能静默使用七维或不完整统计量。"""
    save_file(
        {"observation.state.min": torch.zeros(7), "observation.state.max": torch.ones(7)},
        checkpoint / "stats.safetensors",
    )
    root, output = tmp_path / "runs", tmp_path / "out"
    make_run(root, "run", [[0, 0, 0, 0, 0, 0, 1]])
    with pytest.raises(ValueError, match="14-dimensional"):
        convert_runs(root, output, checkpoint, config_path=checkpoint / "training.yaml")
    assert not output.exists()


def test_stale_serial_processor_rejected(tmp_path: Path) -> None:
    """串行图像处理器的窗口也必须与训练配置一致，不能只校验相对位姿步骤。"""
    checkpoint = make_checkpoint(tmp_path / "checkpoint", serial=True, relative=False)
    pipeline_path = checkpoint / "policy_preprocessor.json"
    pipeline = json.loads(pipeline_path.read_text())
    pipeline["steps"][0]["config"]["n_obs_steps"] = 3
    pipeline_path.write_text(json.dumps(pipeline))
    root, output = tmp_path / "runs", tmp_path / "out"
    make_run(root, "run", [[0, 0, 0, 0, 0, 0, 1]])
    with pytest.raises(ValueError, match="diffusion_observation_processor"):
        convert_runs(root, output, checkpoint, config_path=checkpoint / "training.yaml")
    assert not output.exists()


def test_reserved_directory_rejected_before_writing(tmp_path: Path, checkpoint: Path) -> None:
    """后续请求中的同名附件目录也要在复制任何运行目录前发现。"""
    root, output = tmp_path / "runs", tmp_path / "out"
    make_run(root, "a", [[0, 0, 0, 0, 0, 0, 1]])
    source, _ = make_run(root, "b", [[0, 0, 0, 0, 0, 0, 1]])
    (source.parent / "model_inputs").mkdir()
    with pytest.raises(FileExistsError, match="reserved"):
        convert_runs(root, output, checkpoint, config_path=checkpoint / "training.yaml")
    assert not output.exists()


@pytest.mark.parametrize("args", [[], ["--config-path", "train.yaml"], ["--checkpoint", "model"]])
def test_cli_requires_training_config_and_checkpoint(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    """命令行必须显式给出两种配置来源，避免继续使用固定实验默认值。"""
    monkeypatch.setattr(sys, "argv", ["convert_rm75b_observations.py", *args])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


@pytest.mark.parametrize("text", ["x=1, y=2", "x=nan, y=2, z=3", "x=1e999, y=2, z=3"])
def test_invalid_target(tmp_path: Path, text: str) -> None:
    """拒绝缺少分量和非有限目标值。"""
    target = tmp_path / "target.txt"
    target.write_text(text)
    with pytest.raises(ValueError):
        read_target(target)
