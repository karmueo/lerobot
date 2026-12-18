#!/usr/bin/env bash
# 由关节角脚本加载。调用方提供 usage，解析成功后将显式路径写入 config_path。
parse_config_path() {
  case "${1-}" in
    -h|--help) usage; exit 0 ;;
    --config_path)
      if [[ $# -eq 2 ]]; then
        config_path="$2"
        return
      fi
      ;;
    --config_path=*)
      if [[ $# -eq 1 ]]; then
        config_path="${1#--config_path=}"
        return
      fi
      ;;
  esac
  # 参数不完整时不能回退到默认配置，否则可能误启动训练。
  usage >&2
  exit 2
}

# 新训和微调各自提供默认 YAML，只有显式传参时才覆盖默认值。
launch_act_joints() {
  if (( $# )); then
    parse_config_path "$@"
  fi
  if [[ ! -f "$config_path" || ( "$config_path" != *.yaml && "$config_path" != *.yml ) ]]; then
    echo "请指定存在的 .yaml/.yml 关节角训练配置文件: $config_path" >&2
    exit 2
  fi

  # 配置文件路径相对于调用目录，YAML 内的数据路径相对于仓库根目录。
  if [[ "$config_path" != /* ]]; then
    config_path="$PWD/$config_path"
  fi
  cd -- "$script_dir/.."
  local training_timestamp training_entry
  training_timestamp="$(date +%Y-%m-%d_%H-%M-%S_%N)"
  training_entry="$(uv run --locked --extra training which lerobot-train)"
  exec uv run --locked --extra training python scripts/launch_handumi_training.py \
    --config-path "$config_path" --training-entry "$training_entry" --timestamp "$training_timestamp"
}
