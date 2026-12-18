#!/usr/bin/env bash
# 使用双帧关节角配置训练 ACT，GPU 编号和输出目录由公共启动器处理。
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config_path="$script_dir/config/umi/act_handumi_joints_train.yaml"

usage() {
  printf '用法: %s [--config_path <关节角训练 YAML 文件>]\n' "$0"
  printf '默认配置: %s\n' "$config_path"
}

source "$script_dir/act_handumi_joints_common.sh"
launch_act_joints "$@"
