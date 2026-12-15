# UMI ACT 关节角训练与离线评估

从仓库根目录用 Bash 执行以下命令。需要 Python 3.12 或更高版本、uv、两张可用的 RTX 5090，以及可读的 LeRobot v3.0 UMI 数据。数据目录需包含 `meta`、`data` 和 `videos`，关节状态和动作的归一化统计须来自按任务随机留出 10%（种子 `1000`）后的训练回合。训练会在 `outputs/train/` 下写入检查点和日志，离线评估仍需读取原数据目录。[训练依赖](../../pyproject.toml) · [数据集划分](../../src/lerobot/datasets/factory.py)

`observation.state[t]` 为当前帧的 IK 关节目标，`action[t]` 为下一帧的绝对关节目标，均按 `joint1.pos` 至 `joint7.pos` 排列，单位为弧度。若加入右夹爪，将归一化开度追加为状态和动作的第 8 维，并同步更新特征定义和统计。

## 1.1 安装训练依赖

```bash
# 安装数据读取、训练和 Trackio 所需依赖
uv sync \
  --locked \
  --extra training
```

首次训练需准备 `ResNet18_Weights.IMAGENET1K_V1`，用于初始化 ACT 的视觉骨干。[训练依赖](../../pyproject.toml) · [ACT 配置](../../src/lerobot/policies/act/configuration_act.py)

表 1 uv sync 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--locked` | 要求锁文件有效且与项目配置一致 | 行为控制 | 默认关闭 |
| `--extra` | 安装指定的可选依赖组 | 输入值 | 默认不安装额外依赖组；本流程使用 `training` |

## 1.2 启动双卡训练

将 `act_data` 改为实际数据目录。已有 ACT 检查点时可直接执行 [1.3 微调训练](#13-微调训练)。

```bash
# 指定已准备好的数据目录，并为本次运行生成带时间戳的输出路径
act_data="/path/to/prepared/umi-joints-passed"
act_run="outputs/train/act_rm75b_joints_$(date +%Y%m%d_%H%M%S_%N)"

# 将管道中训练进程的失败反映为退出状态
set -o pipefail

# 创建训练日志和运行目录的父目录
mkdir -p \
  outputs/train
```

表 2 Bash 准备参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `act_data` | 指定 LeRobot 数据 | 输入目录 | 必填，替换示例路径 |
| `act_run`、`date +格式` | 生成本次运行的路径 | 输出目录 | 示例为 `outputs/train/act_rm75b_joints_<时间戳>` |
| `set -o pipefail` | 将训练进程失败反映到管道退出状态 | 行为控制 | Bash 默认关闭 |
| `mkdir -p 路径`、`--parents` | 创建所需的父目录 | 输出目录 | 路径必填，启用 `-p` 后容许目录已存在 |

```bash
# 用 GPU 0 和 1 从头训练 ACT，将标准输出和错误写入同一日志
CUDA_VISIBLE_DEVICES=0,1 uv run \
  --locked \
  --extra training \
  torchrun \
  --standalone \
  --nproc-per-node=2 \
  -m \
  lerobot.scripts.lerobot_train \
  --dataset.root="$act_data" \
  --dataset.repo_id=local/umi-joints-passed \
  --dataset.video_backend=torchcodec \
  --dataset.eval_split=0.1 \
  --dataset.eval_split_strategy=random \
  --dataset.eval_split_seed=1000 \
  --seed=1000 \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.n_obs_steps=2 \
  --policy.chunk_size=50 \
  --policy.n_action_steps=10 \
  --policy.optimizer_lr=1e-5 \
  --policy.optimizer_lr_backbone=1e-5 \
  --policy.dropout=0.1 \
  --policy.kl_weight=10 \
  --accelerator.mixed_precision=bf16 \
  --accelerator.gradient_accumulation.steps=1 \
  --batch_size=10 \
  --num_workers=8 \
  --steps=30000 \
  --eval_steps=2000 \
  --save_freq=2000 \
  --save_checkpoint=true \
  --keep_best_and_last=true \
  --log_freq=200 \
  --trackio.enable=true \
  --trackio.project=lerobot \
  --trackio.run_name="${act_run##*/}" \
  --output_dir="$act_run" 2>&1 |
  # 在终端显示训练输出并保存日志
  tee \
    "$act_run.log"
```

示例使用单机双卡 DDP，每卡 batch 为 10，有效 batch 为 20。`$act_run/checkpoints/last` 指向最近一次定期或最终保存的检查点，`best` 指向留出集损失最低的检查点。两者可指向同一步。保存后会清理已无链接引用的受管检查点，启用保留策略前生成的旧检查点需另行处理。[训练入口](../../src/lerobot/scripts/lerobot_train.py) · [检查点清理逻辑](../../src/lerobot/common/train_utils.py)

### 多帧观测与部署

`--policy.n_obs_steps=2` 使用同一回合的前一帧和当前帧。30 Hz 数据的相邻帧间隔约 33 ms，回合开头缺少的历史用首帧补齐。两帧共享视觉骨干，图像和状态使用可学习的时间位置编码。50 步预测的起点保持不变。单帧检查点仍按原配置加载，双帧策略需训练新增的时间编码。

部署时每个回合开始调用 `policy.reset()`。逐帧调用 `select_action` 会在动作出队期间继续更新历史。直接调用 `predict_action_chunk` 时，单帧输入每调用一次推进一帧。如果只在重规划时调用（例如每 24 步），请在采集端缓存连续观测，按从旧到新的顺序传入完整窗口。

双帧输入中，纯七关节模型的状态形状为 `[B, 2, 7]`，加入右夹爪后为 `[B, 2, 8]`。每路图像形状为 `[B, 2, 3, H, W]`。显式窗口不读写策略缓存，ONNX 也要求完整窗口。

表 3 双卡训练与日志参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `CUDA_VISIBLE_DEVICES`（环境变量） | 设置训练可见的 GPU 及顺序 | 输入值 | 未设置时使用环境可见的 GPU；示例 `0,1` |
| `uv run` 的命令位置参数 | 选择项目环境中要运行的命令 | 输入值 | 本节使用 `torchrun`，`--locked` 和 `--extra` 见表 1 |
| `--standalone` | 为单机训练自动配置进程会合 | 行为控制 | 默认关闭 |
| `--nnodes` | 设置训练节点数 | 输入值 | 默认单节点，支持正整数或 `最小节点数:最大节点数` |
| `--nproc-per-node`、`--nproc_per_node` | 设置每节点训练进程数 | 输入值 | 默认 `1`；支持正整数或 `gpu`、`cpu`、`xpu`、`auto`；示例 `2` |
| `-m`、`--module` 与位置参数 | 按 Python 模块名运行入口 | 行为控制、输入值 | 默认按脚本路径启动；示例模块 `lerobot.scripts.lerobot_train` |
| `--dataset.root` | 指定本地训练数据 | 输入目录 | 默认未设置，按数据集 ID 查找；本流程显式传入 `$act_data` |
| `--dataset.repo_id` | 指定数据集标识 | 输入值 | 必填，格式为 `命名空间/名称`；示例 `local/umi-joints-passed` |
| `--dataset.video_backend` | 选择视频解码后端 | 输入值 | 默认在 TorchCodec 可加载时使用 `torchcodec`，否则使用 `pyav`；本例指定 `torchcodec` |
| `--dataset.eval_split` | 设置各任务的留出回合比例 | 输入值 | 默认 `0.0`；支持 `[0, 1)`，示例 `0.1` |
| `--dataset.eval_split_strategy` | 选择留出回合的方式 | 输入值 | 默认 `tail`（尾部留出）；也支持 `random`，示例用后者 |
| `--dataset.eval_split_seed` | 固定随机留出的回合 | 输入值 | 整数；默认及示例均为 `1000` |
| `--seed` | 固定模型初始化和数据加载等训练随机过程 | 输入值 | 默认 `1000`；支持整数或 `null` |
| `--policy.type` | 选择策略类型 | 输入值 | 新训需指定；本流程使用 `act` |
| `--policy.device` | 指定策略设备 | 输入值 | 默认自动选择；本流程使用 `cuda` |
| `--policy.push_to_hub` | 控制训练结束后是否上传模型 | 行为控制 | 默认 `true`；示例 `false` |
| `--policy.n_obs_steps` | 每次预测使用的连续观测帧数，包含当前帧 | 输入值 | 正整数，默认 `1`，示例 `2` |
| `--policy.chunk_size` | 设置每次预测的动作步数 | 输入值 | 正整数，默认 `100`；示例 `50`，在 30 Hz 下约 1.67 秒 |
| `--policy.n_action_steps` | 设置每次预测中用于执行的前缀步数 | 输入值 | 默认 `100`，须小于等于动作块长度；示例 `10`，约 0.33 秒 |
| `--policy.optimizer_lr` | 设置 ACT 主网络的 AdamW 学习率 | 输入值 | 浮点数；默认及示例均为 `1e-5` |
| `--policy.optimizer_lr_backbone` | 设置视觉骨干的学习率 | 输入值 | 浮点数；默认及示例均为 `1e-5` |
| `--policy.dropout` | 设置 Transformer 的 dropout 概率 | 输入值 | 支持 `[0, 1]`；默认及示例均为 `0.1` |
| `--policy.kl_weight` | 设置 VAE 的 KL 散度损失权重 | 输入值 | 浮点数；默认及示例均为 `10` |
| `--accelerator.mixed_precision` | 设置自动混合精度模式 | 输入值 | 默认 `no`；支持 `no`、`fp16`、`bf16`，示例 `bf16` |
| `--accelerator.gradient_accumulation.steps` | 设置每次参数更新累积的批次数 | 输入值 | 正整数；默认及示例均为 `1` |
| `--batch_size` | 设置每个训练进程的批大小 | 输入值 | 正整数，默认 `8`；示例每卡 `10` |
| `--num_workers` | 设置每个训练进程的数据加载进程数 | 输入值 | 非负整数，默认 `4`；示例 `2`，`0` 表示在训练进程内加载 |
| `--steps` | 设置训练的参数更新步数 | 输入值 | 正整数，默认 `100000`；示例 `30000` |
| `--eval_steps` | 设置训练期间的留出集损失计算间隔 | 行为控制 | 默认 `0`（关闭）；示例 `2000`，要求留出比例大于 `0` |
| `--save_freq` | 设置定期保存检查点的间隔 | 行为控制 | 默认 `20000`；示例 `2000`，非正数关闭定期保存 |
| `--save_checkpoint` | 启用检查点保存 | 行为控制 | 默认及示例均为 `true` |
| `--keep_best_and_last` | 按留出集损失保留 `best`，并保留最新的 `last` | 行为控制 | 默认 `false`；示例 `true`，要求 `save_checkpoint=true` 且 `eval_steps > 0` |
| `--log_freq` | 设置终端和 Trackio 的指标记录间隔 | 行为控制 | 默认及示例均为 `200`；非正数关闭定期记录 |
| `--trackio.enable` | 启用 Trackio 指标记录 | 行为控制 | 默认 `false`；示例 `true` |
| `--trackio.project` | 指定 Trackio 项目 | 输入值 | 默认及示例均为 `lerobot` |
| `--trackio.run_name` | 指定仪表盘中的运行名 | 输入值 | 默认自动生成 `<job_name>-<短 ID>`；示例取 `act_run` 的目录名 |
| `--output_dir` | 存放检查点、划分清单和训练配置 | 输出目录 | 默认按时间与任务名生成目录；新训时显式传入的目录须尚未存在 |
| `2>&1`、`tee 日志文件` | 合并错误与标准输出，同时写入终端和日志文件 | 输入流、输出文件 | 示例写入 `$act_run.log`；默认覆盖同名文件，可用 `-a` 或 `--append` 追加 |

更多配置见本仓库的定义。[训练配置](../../src/lerobot/configs/train.py) · [数据集与 Trackio 配置](../../src/lerobot/configs/default.py) · [ACT 配置](../../src/lerobot/policies/act/configuration_act.py) · [混合精度配置](../../src/lerobot/configs/accelerator.py)

## 1.3 微调训练

将 `act_base` 改为旧运行的 `checkpoints/best/pretrained_model` 实际路径。也可选择 `last/pretrained_model` 或具体步数目录下的 `pretrained_model`。保留其中的 `config.json`、`model.safetensors` 和处理器文件。微调会加载已有策略和权重，以新优化器从第 0 步计数，并写入新的运行目录。[配置加载](../../src/lerobot/configs/train.py) · [权重加载](../../src/lerobot/policies/pretrained.py) · [训练入口](../../src/lerobot/scripts/lerobot_train.py)

将 `act_data` 改为原数据目录或兼容的新数据目录。新数据须沿用检查点的相机键、关节状态和动作定义，包括维度、顺序和单位。7 维权重对应 7 维数据，含右夹爪的权重对应 8 维数据。动作块长度沿用模型配置。微调会用当前数据的统计量更新处理器，换数据时按文首的留出规则准备统计量。[策略工厂](../../src/lerobot/policies/factory.py) · [ACT 模型结构](../../src/lerobot/policies/act/modeling_act.py) · [归一化统计覆盖](../../src/lerobot/processor/normalize_processor.py)

```bash
# 指定已有模型、微调数据和本次运行路径
act_base="outputs/train/act_rm75b_joints_<旧时间戳>/checkpoints/best/pretrained_model"
act_data="/path/to/prepared/umi-joints-passed"
act_run="outputs/train/act_rm75b_joints_finetune_$(date +%Y%m%d_%H%M%S_%N)"

# 将管道中训练进程的失败反映为退出状态
set -o pipefail

# 创建训练日志和运行目录的父目录
mkdir -p \
  outputs/train

# 双卡加载已有 ACT 权重，以较低学习率微调 8000 步
CUDA_VISIBLE_DEVICES=0,1 uv run \
  --locked \
  --extra training \
  torchrun \
  --standalone \
  --nproc-per-node=2 \
  -m \
  lerobot.scripts.lerobot_train \
  --dataset.root="$act_data" \
  --dataset.repo_id=local/umi-joints-passed \
  --dataset.video_backend=torchcodec \
  --dataset.eval_split=0.1 \
  --dataset.eval_split_strategy=random \
  --dataset.eval_split_seed=1000 \
  --policy.path="$act_base" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.pretrained_backbone_weights=null \
  --policy.optimizer_lr=1e-6 \
  --policy.optimizer_lr_backbone=1e-6 \
  --resume=false \
  --accelerator.mixed_precision=bf16 \
  --batch_size=10 \
  --num_workers=8 \
  --steps=8000 \
  --eval_steps=1000 \
  --save_freq=1000 \
  --keep_best_and_last=true \
  --trackio.enable=true \
  --trackio.project=lerobot \
  --trackio.run_name="${act_run##*/}" \
  --output_dir="$act_run" 2>&1 |
  # 在终端显示微调输出并保存日志
  tee \
    "$act_run.log"
```

学习率和步数为示例。微调的 `best` 和 `last` 位于新运行的 `$act_run/checkpoints/` 下。原任务中断后如需恢复优化器和步数，请用 `--resume=true` 续训，并将 `--config_path` 指向原检查点的 `pretrained_model/train_config.json`。[恢复训练配置](../../src/lerobot/configs/train.py) · [检查点状态恢复](../../src/lerobot/common/train_utils.py)

表 4 微调新增参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `act_base` | 指定旧运行的 ACT 模型目录 | 输入目录 | 必填，替换示例中的旧时间戳或填入实际路径 |
| `--policy.path` | 加载已有策略配置、权重和处理器 | 输入目录或标识 | 默认未设置，支持本地模型目录或 Hub 仓库 ID；与 `--policy.type` 互斥 |
| `--policy.pretrained_backbone_weights` | 选择构建视觉骨干时使用的 torchvision 初始化权重 | 输入值 | 新训默认 `ResNet18_Weights.IMAGENET1K_V1`；微调示例用 `null` 跳过额外初始化，由完整检查点提供骨干权重 |
| `--resume` | 是否恢复训练状态 | 行为控制 | 默认 `false`；恢复时用 `true` 和 `--config_path`，微调示例用 `false` |
| `--config_path` | 读取训练配置 | 输入文件、目录或标识 | 默认未设置；本地续训可指定 `pretrained_model/train_config.json` 或其所在目录 |

其余参数见表 1 至表 3。

## 1.4 查看训练曲线

训练需启用 `--trackio.enable=true`。在训练主机上用同一账户另开终端，从仓库根目录执行。如果训练时设置过 `TRACKIO_DIR` 或 `HF_HOME`，在新终端沿用相同设置。[Trackio 日志实现](../../src/lerobot/common/trackio_utils.py)

在可信局域网内开放仪表盘。分享时使用只读链接，妥善保管写入链接里的 `write_token`。[局域网配置示例](./umi_dp_相对回合起始位_训练.md#33-查看训练曲线)

```bash
# 启动可从局域网访问的 Trackio 仪表盘
uv run \
  --locked \
  --extra training \
  trackio show \
  --project lerobot \
  --host 0.0.0.0
```

保持仪表盘终端运行。从 `Trackio UI launched at` 一行复制查看链接，将主机名换成训练主机的局域网 IPv4 地址，保留日志中的端口，再从另一台机器打开。例如主机地址为 `192.168.1.20`、端口为 `7860` 时，访问 `http://192.168.1.20:7860/?project=lerobot`。`127.0.0.1` 和 `localhost` 指向浏览器所在的机器。

如果无法访问，确认两台机器所在网段可互通，并检查训练主机的防火墙是否允许该 TCP 端口入站。

在 `lerobot` 项目中选择与输出目录同名的运行，查看 `train/loss`、`train/l1_loss`、`train/kld_loss` 和用于选择 `best` 的 `eval/eval_loss`。从头训练示例每 2000 步评估一次，微调示例每 1000 步评估一次。

表 5 trackio show 参数（[锁定版本 0.45.0](../../uv.lock#L7548)）

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--project` | 打开指定项目的仪表盘 | 输入值 | 默认显示项目列表；示例 `lerobot` |
| `dashboard` | 选择仪表盘类型 | 输入值 | 默认打开项目仪表盘；可传位置参数 `registry` 打开注册表，此时省略 `--project` |
| `--host` | 设置仪表盘监听地址 | 输入值 | 省略时使用 `GRADIO_SERVER_NAME`，默认 `127.0.0.1`。本例 `0.0.0.0` 监听所有 IPv4 网卡，也可指定本机 IP |
| `--theme` | 兼容旧版主题选项 | 输入值 | 默认 `default`，Trackio 0.45.0 忽略此项 |
| `--mcp-server` | 启用仪表盘 MCP 接口 | 行为控制 | 默认关闭，启用需安装 `trackio[mcp]` |
| `--footer` | 显示仪表盘页脚 | 行为控制 | 默认启用 |
| `--no-footer` | 隐藏通过写入链接打开的仪表盘页脚 | 行为控制 | 默认关闭 |
| `--color-palette` | 设置曲线配色 | 输入值 | 接受逗号分隔的十六进制颜色；省略时读取 `TRACKIO_COLOR_PALETTE`，再回退到内置配色 |
| `--frontend` | 指定自定义仪表盘目录 | 输入目录 | 接受前端目录；省略时按环境变量、Trackio 配置和内置前端的顺序查找 |
| `GRADIO_SERVER_PORT`（环境变量） | 设置查找空闲端口的起点 | 输入值 | TCP 端口号，默认从 `7860` 起依次尝试 |
| `TRACKIO_DIR`（环境变量） | 指定本地 Trackio 数据库目录 | 输入目录 | 默认使用 Hugging Face 缓存目录下的 `trackio` |
| `HF_HOME`（环境变量） | 设置 Hugging Face 缓存根目录 | 输入目录 | 通常为 `~/.cache/huggingface`；设置 `TRACKIO_DIR` 时优先用后者定位 Trackio 数据库 |
| `-h`、`--help` | 显示子命令帮助 | 输出到终端 | 默认关闭 |

## 1.5 离线评估

保留检查点中的模型权重、处理器、`train_config.json` 和 `split_manifest.json`，并确保配置记录的本地数据路径可读。将 `act_run` 指向要评估的训练或微调运行目录。[关节角评估脚本](../../scripts/eval_act_handumi_joints.py)

```bash
# 如果换了终端，取消下一行注释并填入实际运行目录
# act_run="outputs/train/<运行目录名>"

# 在已保存的留出回合上评估最新检查点
HF_HUB_OFFLINE=1 uv run \
  --locked \
  --extra training \
  python -m scripts.eval_act_handumi_joints \
  --checkpoint "$act_run/checkpoints/last" \
  --device cuda:0
```

要评估验证损失最低的检查点，将命令中的 `checkpoints/last` 改为 `checkpoints/best`。

示例模型会输出前 10 步和完整 50 步的逐关节 MAE（平均绝对误差）与 P95（绝对误差第 95 百分位），单位为度。8 维模型还会输出右夹爪开度的 MAE。

评估只选取历史观测和动作块都无需补帧的窗口。每个留出回合至少需要 `n_obs_steps + chunk_size + windows_per_episode - 2` 帧。按双帧观测、50 步动作块和默认 8 个窗口计算，至少需要 58 帧。较短的回合可调小 `--windows-per-episode`，只取 1 个窗口也需要 51 帧。[窗口采样](../../src/lerobot/utils/umi_evaluation.py)

表 6 关节角离线评估参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `HF_HUB_OFFLINE`（环境变量） | 禁用 Hugging Face Hub 请求 | 行为控制 | 默认未设置；本例用 `1` |
| `python -m` 与模块名 | 按模块名运行评估脚本 | 输入值 | 本节使用 `scripts.eval_act_handumi_joints`；uv 参数见表 1 |
| `--checkpoint` | 指定模型和划分清单所在的检查点 | 输入目录 | 必填；接受 `checkpoints/last`、`checkpoints/best`、具体步数目录或其 `pretrained_model` 子目录 |
| `--device` | 指定模型推理设备 | 输入值 | 默认 `cuda:0`；可用 `cpu` 或可见的 CUDA 设备 |
| `--windows-per-episode` | 设置每个留出回合抽取的完整窗口数 | 输入值 | 默认 `8`；须为正整数，且每个回合有足够的完整窗口 |
| `--batch-size` | 设置每批推理的窗口数 | 输入值 | 默认 `1`；支持正整数 |
| `-h`、`--help` | 显示脚本参数说明 | 输出到终端 | 默认关闭 |
