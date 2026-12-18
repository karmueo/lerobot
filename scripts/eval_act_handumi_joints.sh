#!/usr/bin/env bash
# 在仓库根目录加载评估模块，检查点和训练配置中的相对路径均以此为基准。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# 禁止访问 Hugging Face Hub，参数校验和默认值由关节角评估入口统一处理。
export HF_HUB_OFFLINE=1
exec uv run --locked --extra training python -m scripts.eval_act_handumi_joints "$@"
