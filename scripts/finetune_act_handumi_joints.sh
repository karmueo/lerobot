#!/usr/bin/env bash
# 关节角 ACT 微调入口，默认加载已有模型的微调配置。
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config_path="$script_dir/config/umi/act_handumi_joints_finetune.yaml"

usage() {
  printf '用法: %s [--config_path <关节角微调 YAML 文件>]\n' "$0"
  printf '默认配置: %s\n' "$config_path"
  printf '微调前请将 policy.path 设为已有模型的 pretrained_model 目录。\n'
}

source "$script_dir/act_handumi_joints_common.sh"
launch_act_joints "$@"
