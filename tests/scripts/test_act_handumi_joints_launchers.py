"""通过模拟 uv 捕获关节角脚本的实际参数，不启动 GPU 任务。"""

import json
import subprocess
from pathlib import Path

import pytest

from tests.scripts.test_train_dp_handumi_tcp import training_capture as training_capture

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.mark.parametrize("mode", ["train", "finetune"])
@pytest.mark.parametrize("form", ["default", "space", "equals"])
def test_joints_yaml(
    tmp_path: Path, training_capture: tuple[Path, dict[str, str]], mode: str, form: str
) -> None:
    """从仓库外启动时，默认配置随入口变化，自定义相对路径按调用目录解释。"""
    capture, env = training_capture
    script = SCRIPTS / f"{mode}_act_handumi_joints.sh"
    config = SCRIPTS / "config/umi" / f"act_handumi_joints_{mode}.yaml"
    args: list[str] = []
    if form != "default":
        custom = tmp_path / "joint config.yml"
        custom.write_bytes(config.read_bytes())
        config = custom
        args = ["--config_path", config.name] if form == "space" else [f"--config_path={config.name}"]
    subprocess.run([script, *args], cwd=tmp_path, env=env, check=True)
    command = capture.read_text().splitlines()
    assert f"--config_path={config}" in command
    assert "--nproc-per-node=2" in command
    assert json.loads(capture.with_suffix(".json").read_text())["CUDA_VISIBLE_DEVICES"] == "0,1"


@pytest.mark.parametrize("mode", ["train", "finetune", "resume"])
@pytest.mark.parametrize("args", [["--config_path"], ["--config_path="], ["--unknown"], ["missing.yaml"]])
def test_joints_invalid_arguments(
    tmp_path: Path, training_capture: tuple[Path, dict[str, str]], mode: str, args: list[str]
) -> None:
    """配置路径错误时须在调用 uv 前退出，不能回退到默认训练配置。"""
    capture, env = training_capture
    result = subprocess.run([SCRIPTS / f"{mode}_act_handumi_joints.sh", *args], cwd=tmp_path, env=env)
    assert result.returncode == 2
    assert not capture.exists()


@pytest.mark.parametrize("explicit", [False, True])
def test_joints_resume(tmp_path: Path, training_capture: tuple[Path, dict[str, str]], explicit: bool) -> None:
    """目录和配置文件两种入口都应保留 last 链接，复用原输出目录。"""
    capture, env = training_capture
    run = tmp_path / "original run"
    checkpoint = run / "checkpoints/002000"
    (checkpoint / "pretrained_model").mkdir(parents=True)
    last = checkpoint.parent / "last"
    last.symlink_to(checkpoint.name)
    config = last / "pretrained_model/train_config.json"
    config.write_text("{}")
    args = ["--config_path", str(config)] if explicit else [run.name]
    subprocess.run([SCRIPTS / "resume_act_handumi_joints.sh", *args], cwd=tmp_path, env=env, check=True)
    command = capture.read_text().splitlines()
    assert command[-2:] == ["--resume=true", f"--config_path={config}"]
    assert "--nproc-per-node=2" in command
    assert Path(f"{run}.log").exists()


def test_joints_eval(training_capture: tuple[Path, dict[str, str]]) -> None:
    """离线评估须禁用 Hub 并原样传递检查点和推理设备。"""
    capture, env = training_capture
    args = ["--checkpoint", "run with spaces/checkpoints/best", "--device", "cpu"]
    subprocess.run([SCRIPTS / "eval_act_handumi_joints.sh", *args], env=env, check=True)
    assert capture.read_text().splitlines()[-6:] == ["-m", "scripts.eval_act_handumi_joints", *args]
    assert json.loads(capture.with_suffix(".json").read_text())["HF_HUB_OFFLINE"] == "1"
