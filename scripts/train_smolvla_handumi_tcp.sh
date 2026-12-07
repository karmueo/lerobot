#!/usr/bin/env bash
# 使用保存的 SmolVLA 基础权重微调七维 HandUMI；公共启动器负责选卡和独立输出目录。
set -euo pipefail

usage() {
  printf '用法: %s --config_path <微调 YAML 文件>\n' "$0"
}

config_path=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --config_path)
      if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
        echo "--config_path 需要微调 YAML 文件路径" >&2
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
# 配置文件相对调用目录解析；配置内的数据路径始终相对仓库根目录解析。
if [[ "$config_path" != /* ]]; then
  config_path="$PWD/$config_path"
fi
training_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$training_repo_root"
training_timestamp="$(date +%Y-%m-%d_%H-%M-%S_%N)"
training_entry="$(uv run --locked --extra training --extra smolvla which lerobot-train)"
exec uv run --locked --extra training --extra smolvla python scripts/launch_handumi_training.py \
  --config-path "$config_path" --training-entry "$training_entry" --timestamp "$training_timestamp"
