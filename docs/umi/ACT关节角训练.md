# UMI ACT 关节角训练与离线评估

从仓库根目录执行以下命令。使用两张 RTX 5090 和已准备好的 LeRobot v3.0 UMI 数据训练 RM75B ACT。数据目录需包含 `meta`、`data` 和 `videos`，其中关节状态和动作的归一化统计须来自按任务随机留出 10%（种子 `1000`）后的训练回合。保留该目录供离线评估使用。

`observation.state[t]` 为当前帧的 IK 关节目标，`action[t]` 为下一帧的绝对关节目标，均按 `joint1.pos` 至 `joint7.pos` 排列，单位为弧度。若加入右夹爪，将归一化开度追加为状态和动作的第 8 维，并同步更新特征定义和统计。

## 1.1 安装训练依赖

~~~bash
# 安装数据读取、训练和 Trackio 所需依赖
uv sync \
  --locked \
  --extra training
~~~

首次训练需准备 `ResNet18_Weights.IMAGENET1K_V1`，用于初始化 ACT 的视觉骨干。[训练依赖](../../pyproject.toml) · [ACT 配置](../../src/lerobot/policies/act/configuration_act.py)

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--locked` | 要求锁文件有效且与项目配置一致 | 行为控制 | 默认关闭 |
| `--extra` | 安装指定的可选依赖组 | 输入值 | 默认不安装额外依赖组；本流程使用 `training` |

## 1.2 启动双卡训练

把 `act_data` 改为已准备好的数据目录。每卡 batch 为 4，双卡有效 batch 为 8。运行名与输出目录名一致。

~~~bash
# 指定已准备好的数据目录，并为本次运行生成带时间戳的输出路径
act_data="/path/to/prepared/umi-joints-passed"
act_run="outputs/train/act_rm75b_joints_$(date +%Y%m%d_%H%M%S_%N)"

# 将管道中训练进程的失败反映为退出状态
set -o pipefail

# 创建训练日志和运行目录的父目录
mkdir -p \
  outputs/train

# 用 Bash 数组组织训练命令，保留每个参数的边界
act_train_cmd=(
  uv run  # 通过 uv 在项目环境中运行训练命令
  --locked  # 要求锁文件与项目配置一致
  --extra training  # 启用 training 可选依赖组
  torchrun  # 启动 PyTorch 分布式训练
  --standalone  # 自动配置单机训练进程的会合
  --nproc-per-node=2  # 在本机启动两个训练进程，每张 GPU 一个
  -m lerobot.scripts.lerobot_train  # 按模块名运行 LeRobot 训练入口
  --dataset.root="$act_data"  # 指定本地训练数据目录
  --dataset.repo_id=local/umi-joints-passed  # 指定数据集标识
  --dataset.video_backend=pyav  # 使用 PyAV 解码观测视频
  --dataset.eval_split=0.1  # 从各任务中留出 10% 的回合用于评估
  --dataset.eval_split_strategy=random  # 随机选择留出回合
  --dataset.eval_split_seed=1000  # 固定随机划分回合的种子
  --seed=1000  # 设置模型初始化和数据加载等过程的随机种子
  --policy.type=act  # 训练 ACT 策略
  --policy.device=cuda  # 在 CUDA GPU 上运行策略
  --policy.push_to_hub=false  # 关闭训练结束后的模型上传
  --policy.chunk_size=50  # 每次预测包含 50 步的动作块
  --policy.n_action_steps=10  # 推理时执行动作块的前 10 步，再重新预测
  --policy.optimizer_lr=1e-5  # 设置 ACT 主网络的 AdamW 学习率
  --policy.optimizer_lr_backbone=1e-5  # 设置视觉骨干网络的学习率
  --policy.dropout=0.1  # 将 Transformer 的 dropout 概率设为 10%
  --policy.kl_weight=10  # 将 VAE 的 KL 散度损失权重设为 10
  --accelerator.mixed_precision=bf16  # 启用 BF16 混合精度训练
  --accelerator.gradient_accumulation.steps=1  # 每个批次结束后更新一次参数
  --batch_size=4  # 每张 GPU 的批大小为 4
  --num_workers=2  # 每个训练进程使用两个数据加载子进程
  --steps=30000  # 训练共执行 30000 次参数更新
  --eval_steps=2000  # 每 2000 步计算一次留出集损失
  --save_freq=2000  # 每 2000 步及训练结束时保存检查点
  --save_checkpoint=true  # 启用检查点保存
  --keep_best_and_last=true  # 只保留最佳和最新的受管检查点
  --log_freq=200  # 每 200 步记录一次训练指标
  --trackio.enable=true  # 启用 Trackio 指标记录
  --trackio.project=lerobot  # 将指标记录到 lerobot 项目
  --trackio.run_name="${act_run##*/}"  # 取输出目录的末级目录名作为 Trackio 运行名
  --output_dir="$act_run"  # 指定检查点、划分清单和训练配置的输出目录
)

# 让训练进程仅看到 GPU 0 和 1，并将标准错误合并到标准输出
CUDA_VISIBLE_DEVICES=0,1 "${act_train_cmd[@]}" 2>&1 |
  # 在终端显示输出，同时写入本次训练的日志文件
  tee "$act_run.log"
~~~

训练使用单机双卡 DDP。检查点保存在 `$act_run/checkpoints/`。`last` 指向最近一次定期保存或训练结束时保存的检查点，`best` 指向留出集 `eval_loss` 最低的检查点。两个链接可以指向同一个步数目录。保存后会自动清理已无链接引用的受管检查点，启用此选项前生成的旧检查点需另行处理。[训练入口](../../src/lerobot/scripts/lerobot_train.py) · [检查点清理逻辑](../../src/lerobot/common/train_utils.py) · [训练配置](../../src/lerobot/configs/train.py) · [数据集与 Trackio 配置](../../src/lerobot/configs/default.py) · [混合精度配置](../../src/lerobot/configs/accelerator.py)

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `act_data`（Shell 变量） | 指向已准备好的 LeRobot 数据 | 输入目录 | 必填；将示例路径替换为实际路径 |
| `act_run`（Shell 变量）、`date +格式` | 生成本次运行的路径 | 输出目录 | 示例自动生成 `outputs/train/act_rm75b_joints_<时间戳>`；`date` 接受以 `+` 开头的格式 |
| `set -o pipefail` | 让管道报告训练进程失败 | 行为控制 | Bash 默认关闭 |
| `mkdir -p 路径`、`--parents` | 按需创建父目录 | 输出目录 | 路径必填；`-p` 默认关闭，启用后容许目录已存在 |
| `CUDA_VISIBLE_DEVICES`（环境变量） | 设置训练可见的 GPU 及顺序 | 输入值 | 未设置时使用环境可见的 GPU；示例 `0,1` |
| `uv run --locked`、`--extra` 与子命令 | 在锁定的项目环境中启动工具 | 行为控制、输入值 | 两个选项的默认行为见安装依赖一节；本节运行 `torchrun` |
| `--standalone` | 为单机训练自动配置进程会合 | 行为控制 | 默认关闭 |
| `--nproc-per-node`、`--nproc_per_node` | 设置每节点训练进程数 | 输入值 | 默认 `1`；支持正整数或 `gpu`、`cpu`、`xpu`、`auto`；示例 `2` |
| `-m`、`--module` 与位置参数 | 按 Python 模块名运行入口 | 行为控制、输入值 | 默认按脚本路径启动；示例模块 `lerobot.scripts.lerobot_train` |
| `--dataset.root` | 指定本地训练数据 | 输入目录 | 默认未设置，按数据集 ID 查找；本流程显式传入 `$act_data` |
| `--dataset.repo_id` | 指定数据集标识 | 输入值 | 必填，格式为 `命名空间/名称`；示例 `local/umi-joints-passed` |
| `--dataset.video_backend` | 选择视频解码后端 | 输入值 | 默认在 TorchCodec 可加载时使用 `torchcodec`，否则使用 `pyav`；示例 `pyav` |
| `--dataset.eval_split` | 设置各任务的留出回合比例 | 输入值 | 默认 `0.0`；支持 `[0, 1)`，示例 `0.1` |
| `--dataset.eval_split_strategy` | 选择留出回合的方式 | 输入值 | 默认 `tail`（尾部留出）；也支持 `random`，示例用后者 |
| `--dataset.eval_split_seed` | 固定随机留出的回合 | 输入值 | 整数；默认及示例均为 `1000` |
| `--seed` | 固定模型初始化和数据加载等训练随机过程 | 输入值 | 默认 `1000`；支持整数或 `null` |
| `--policy.type` | 选择策略类型 | 输入值 | 新训需指定；本流程使用 `act` |
| `--policy.device` | 指定策略设备 | 输入值 | 默认自动选择；本流程使用 `cuda` |
| `--policy.push_to_hub` | 控制训练结束后是否上传模型 | 行为控制 | 默认 `true`；示例 `false` |
| `--policy.chunk_size` | 设置每次预测的动作步数 | 输入值 | 正整数，默认 `100`；示例 `50`，在 30 Hz 下约 1.67 秒 |
| `--policy.n_action_steps` | 设置每次预测中用于执行的前缀步数 | 输入值 | 默认 `100`，须小于等于动作块长度；示例 `10`，约 0.33 秒 |
| `--policy.optimizer_lr` | 设置 ACT 主网络的 AdamW 学习率 | 输入值 | 浮点数；默认及示例均为 `1e-5` |
| `--policy.optimizer_lr_backbone` | 设置视觉骨干的学习率 | 输入值 | 浮点数；默认及示例均为 `1e-5` |
| `--policy.dropout` | 设置 Transformer 的 dropout 概率 | 输入值 | 支持 `[0, 1]`；默认及示例均为 `0.1` |
| `--policy.kl_weight` | 设置 VAE 的 KL 散度损失权重 | 输入值 | 浮点数；默认及示例均为 `10` |
| `--accelerator.mixed_precision` | 设置自动混合精度模式 | 输入值 | 默认 `no`；支持 `no`、`fp16`、`bf16`，示例 `bf16` |
| `--accelerator.gradient_accumulation.steps` | 设置每次参数更新累积的批次数 | 输入值 | 正整数；默认及示例均为 `1` |
| `--batch_size` | 设置每个训练进程的批大小 | 输入值 | 正整数，默认 `8`；示例每卡 `4` |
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

## 1.3 查看训练曲线

~~~bash
# 打开本地 Trackio 项目仪表盘
uv run \
  --locked \
  --extra training \
  trackio show \
  --project lerobot
~~~

在训练机器上用同一用户运行命令，打开终端显示的网址，选择与训练输出目录同名的运行。按训练步数查看总损失 `train/loss`、动作 L1 损失 `train/l1_loss` 和 KL 损失 `train/kld_loss`。

本例每 2000 步记录一次留出集损失 `eval/eval_loss`，用于选择 `best` 检查点。运行须在训练时开启 Trackio 才有曲线。数据库默认在 `~/.cache/huggingface/trackio`；若训练时设置了 `TRACKIO_DIR` 或 `HF_HOME`，查看时使用同样的设置。[Trackio 日志实现](../../src/lerobot/common/trackio_utils.py)

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--project` | 打开指定项目的仪表盘 | 输入值 | 默认显示项目列表；示例 `lerobot` |
| `--host` | 设置仪表盘监听地址 | 输入值 | 默认 `127.0.0.1` |
| `TRACKIO_DIR`（环境变量） | 指定本地 Trackio 数据库目录 | 输入目录 | 默认使用 Hugging Face 缓存目录下的 `trackio` |
| `HF_HOME`（环境变量） | 设置 Hugging Face 缓存根目录 | 输入目录 | 通常为 `~/.cache/huggingface`；设置 `TRACKIO_DIR` 时优先用后者定位 Trackio 数据库 |

## 1.4 离线评估

保留检查点中的模型权重、处理器、`train_config.json` 和 `split_manifest.json`，并确保配置记录的本地数据路径可读。[关节角评估脚本](../../scripts/eval_act_handumi_joints.py)

~~~bash
# 如果换了终端，取消下一行注释并填入实际训练输出目录
# act_run="outputs/train/act_rm75b_joints_<时间戳>"

# 在已保存的留出回合上评估最新检查点
HF_HUB_OFFLINE=1 uv run \
  --locked \
  --extra training \
  python -m scripts.eval_act_handumi_joints \
  --checkpoint "$act_run/checkpoints/last" \
  --device cuda:0
~~~

要评估验证损失最低的检查点，将命令中的 `checkpoints/last` 改为 `checkpoints/best`。

脚本对每个留出回合等间隔抽取完整动作窗口，用检查点保存的处理器将预测还原为关节角。示例模型会输出前 10 步和完整 50 步的逐关节 MAE（平均绝对误差）与 P95（绝对误差第 95 百分位），单位为度。8 维模型还会输出右夹爪归一化开度的 MAE。回合太短时可调小 `--windows-per-episode`，每个回合至少要有一个完整动作块。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `HF_HUB_OFFLINE`（环境变量） | 禁用 Hugging Face Hub 请求 | 行为控制 | 默认未设置；本例用 `1` |
| `--checkpoint` | 指定模型和划分清单所在的检查点 | 输入目录 | 必填；接受 `checkpoints/last`、`checkpoints/best`、具体步数目录或其 `pretrained_model` 子目录 |
| `--device` | 指定模型推理设备 | 输入值 | 默认 `cuda:0`；可用 `cpu` 或可见的 CUDA 设备 |
| `--windows-per-episode` | 设置每个留出回合抽取的完整窗口数 | 输入值 | 默认 `8`；须为正整数，且每个回合有足够的完整窗口 |
| `--batch-size` | 设置每批推理的窗口数 | 输入值 | 默认 `1`；支持正整数 |
| `-h`、`--help` | 显示脚本参数说明 | 输出到终端 | 默认关闭 |
