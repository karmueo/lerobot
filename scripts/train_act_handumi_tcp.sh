#!/usr/bin/env bash
# 按 YAML 训练回合首帧 TCP 参考系下的 ACT；由公共启动器选择 GPU 和输出目录。
set -euo pipefail

usage() {
  printf '用法: %s --config_path <训练 YAML 文件>\n' "$0"
}

config_path=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --config_path)
      if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
        echo "--config_path 需要训练 YAML 文件路径" >&2
        exit 2
      fi
      config_path="$2"
      shift 2
      ;;
    --config_path=*) config_path="${1#--config_path=}"; shift ;;
    *) echo "未知参数: $1" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ -z "$config_path" || ! -f "$config_path" || ( "$config_path" != *.yaml && "$config_path" != *.yml ) ]]; then
  echo "请通过 --config_path 指定存在的 .yaml/.yml 配置文件: $config_path" >&2
  exit 2
fi
# 先保留调用目录对配置路径的解释，再切换到仓库解析 YAML 内的相对数据路径。
if [[ "$config_path" != /* ]]; then
  config_path="$PWD/$config_path"
fi
training_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$training_repo_root"
training_timestamp="$(date +%Y-%m-%d_%H-%M-%S_%N)"
training_entry="$(uv run --locked --extra training which lerobot-train)"
exec uv run --locked --extra training python scripts/launch_handumi_training.py \
  --config-path "$config_path" --training-entry "$training_entry" --timestamp "$training_timestamp"
