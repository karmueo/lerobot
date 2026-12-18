#!/usr/bin/env bash
# 从原运行目录的最近检查点恢复 ACT 关节角双卡训练。
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config_suffix="checkpoints/last/pretrained_model/train_config.json"

usage() {
  printf '用法: %s <原运行目录>\n' "$0"
  printf '      %s --config_path <原运行目录>/%s\n' "$0" "$config_suffix"
}

# 兼容原命令的配置文件参数，保留 last 链接以便定位原运行目录和日志。
if [[ $# -eq 1 && -n "$1" && "$1" != -* ]]; then
  config_path="${1%/}/$config_suffix"
else
  source "$script_dir/act_handumi_joints_common.sh"
  parse_config_path "$@"
fi
if [[ "$config_path" != */"$config_suffix" || ! -f "$config_path" ]]; then
  echo "请指定包含 $config_suffix 的原运行目录，当前配置路径为 $config_path" >&2
  exit 2
fi

# 从调用目录解析路径，再回到仓库根目录读取训练配置中的相对路径。
if [[ "$config_path" != /* ]]; then
  config_path="$PWD/$config_path"
fi
act_run="${config_path%/"$config_suffix"}"
cd -- "$script_dir/.."

# 沿用检查点中的输出目录和训练总步数，追加日志并通过 pipefail 保留训练失败状态。
CUDA_VISIBLE_DEVICES=0,1 uv run --locked --extra training \
  torchrun --standalone --nproc-per-node=2 \
  -m lerobot.scripts.lerobot_train \
  --resume=true \
  --config_path="$config_path" 2>&1 | tee -a "$act_run.log"
