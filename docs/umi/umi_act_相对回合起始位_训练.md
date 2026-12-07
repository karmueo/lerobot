# UMI ACT 相对回合起始位训练与离线评估

本文从已有 LeRobot 数据集开始，使用 ACT 预测回合首帧 TCP 坐标系中的目标动作，并覆盖配置、训练、续训、验证集误差与 RM75B 观测离线诊断。以下命令均从仓库根目录执行。

## 数据与位姿含义

默认数据位于 `data/handumi_data/umi-demo-tcp-dp-240_134`，标识为 `handumi/umi-demo-tcp-dp-240_134`。先检查数据约定：

```bash
cat data/handumi_data/umi-demo-tcp-dp-240_134/meta/fastumi.json
```

要求 `pose_frame=episode_start_tcp`、`action_layout=xyz_rotvec_gripper`、位置单位 `m`、旋转单位 `rad`、夹爪 `normalized_0_1`。当前数据包含251回合、65306帧、30 fps；实际数量以 `meta/info.json` 为准。

状态和动作均为 `[x, y, z, rx, ry, rz, gripper]` 七维，旋转是旋转向量。位姿满足 `T_episode(t) = inverse(T_base(0)) @ T_base(t)`。模型反归一化后的动作是此固定参考系中的目标位姿，**不能逐帧累加，也不能当作相对当前 TCP 的增量**。这套 ACT 使用原生七维处理器，区别于 DP 的14维双参考状态方案。

图像已按目标宽高比居中裁剪，再通过 `INTER_AREA` 缩放到高134、宽240，元数据应为 `image_preprocessing=center_crop_inter_area`。训练直接读取该图像，不再缩放或随机增强。尾部动作补齐由 ACT 的 padding mask 屏蔽，无需人为丢弃尾帧。

## 安装与配置

```bash
uv sync --locked --extra training --extra matplotlib-dep --extra plotly-dep
```

`training` 提供数据读取、训练和 Trackio；后两个 extra 用于 RM75B 的 PNG 和 HTML 图。ACT 不需要 `diffusion` extra。视频读取需要系统安装 ffmpeg，首次训练还需准备 ImageNet ResNet18 权重；已缓存时可以离线使用。

直接使用 [`scripts/config/umi/act_handumi_tcp_train.yaml`](../../scripts/config/umi/act_handumi_tcp_train.yaml)，需要调整实验参数时修改该文件。

| 配置 | 默认值与说明 |
| --- | --- |
| `dataset.root` / `repo_id` | 本地数据目录及数据集标识，更换数据时同时修改 |
| `gpu_ids` | `[0, 1]`；机器 GPU 编号，覆盖继承的 `CUDA_VISIBLE_DEVICES`；单卡改为 `[0]` |
| `batch_size` / `num_workers` | 每卡32 / 每训练进程4；默认双卡有效 batch 为64 |
| `policy.n_obs_steps` | 1；ACT 仅使用当前一帧 |
| `policy.chunk_size` / `n_action_steps` | 预测50步，在线队列使用前10步；30 fps下分别对应约1.67秒和0.33秒 |
| `policy.vision_backbone` | ImageNet预训练 ResNet18 |
| `policy.use_vae` / `kl_weight` | 开启VAE，KL权重10 |
| `policy.optimizer_lr` / `optimizer_lr_backbone` | 均为 `1e-5`；原生AdamW、weight decay `1e-4`、梯度裁剪10，无scheduler |
| `steps` | 30000个优化器更新步，非epoch数 |
| `dataset.eval_split` / `eval_split_seed` | 按回合随机留出10%，种子1000；当前数据为225训练回合、26验证回合 |
| `eval_steps` / `save_freq` | 每1000步验证及保存；结束时也保存 |
| `keep_best_and_last` | 保留验证L1最低的best和最近保存的last |
| `trackio.enable` | 正式训练默认开启；短程验收可关闭 |

数据路径相对仓库根目录解析；脚本的配置文件路径相对调用目录解析。训练超参数仅来自 YAML；使用原生训练预设时，学习率应修改 `policy.optimizer_*`。默认关闭图像增强、EMA、时间集成、Hub推送和环境rollout评估。

## 启动与观察训练

```bash
bash scripts/train_act_handumi_tcp.sh --config_path scripts/config/umi/act_handumi_tcp_train.yaml
```

也支持 `--config_path=scripts/config/umi/act_handumi_tcp_train.yaml`。脚本根据 `gpu_ids` 启动相应数量的进程，自动创建 `outputs/train/act_handumi_tcp_<时间戳>`，所有进程共享该目录。重复执行会创建新的训练运行。

训练总loss是归一化L1加 `10 × KL`；`eval_loss` 仅为归一化L1。两者组成不同，不应直接比较绝对大小。Trackio查看命令：

```bash
uv run --locked --extra training trackio show --project lerobot
```

训练目录中的 `split_manifest.json` 保存实际训练/验证回合，`evaluation_protocol.json` 保存验证协议；checkpoint中也会携带这些文件。模型和优化器状态的关系如下：

```text
checkpoints/
  best/pretrained_model/     # 验证L1最低的模型、处理器、训练配置及划分
  last/pretrained_model/     # 最近保存的模型
  last/training_state/       # 优化器、随机状态及数据顺序等续训状态
```

请使用真实运行路径设置变量，后续命令会复用：

```bash
RUN=outputs/train/act_handumi_tcp_替换为实际时间戳
MODEL="$RUN/checkpoints/best/pretrained_model"
```

## 恢复同一次训练

直接使用保存的 `train_config.json` 和原训练入口恢复，避免普通启动器生成新的输出目录。保留完整 `last` checkpoint，包括同级 `training_state`：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
uv run --locked --extra training torchrun --standalone --nproc-per-node=2 \
  "$(uv run --locked --extra training which lerobot-train)" \
  --config_path="$RUN/checkpoints/last/pretrained_model/train_config.json" \
  --resume=true
```

若此前已完成30000步，可在命令末尾加 `--steps=40000` 延长至40000步。恢复时保持数据、划分与验证协议一致；如修改 GPU 拓扑或 batch，不能保证逐样本顺序完全一致。

## UMI 留出验证集评估

```bash
uv run --locked --extra training python -m scripts.eval_act_handumi_tcp \
  --checkpoint "$RUN/checkpoints/best" \
  --output-dir outputs/eval/act_handumi_validation \
  --device cuda:0 --num-workers 4
```

`--checkpoint` 支持best/last或step目录，以及其 `pretrained_model` 子目录。评估使用保存的配置和划分，拒绝训练/验证回合交集及来源不一致。输出目录必须是新目录。

全验证集计算按有效动作元素加权的归一化L1；其聚合方式与训练面板的batch标量平均不同，数值不保证完全相同。

物理指标每个验证回合等距取8个完整50步窗口，当前数据共208个窗口，不使用尾部补帧。每个窗口预测一次，再分别统计前10步和完整50步的平移欧氏距离（m）、旋转SO(3)测地角（rad）、夹爪绝对误差（0～1尺度）：

| 输出文件 | 内容 |
| --- | --- |
| `manifest.json` | checkpoint文件哈希、数据来源、验证回合、窗口锚点和指标口径 |
| `results.json` | 归一化L1；`executed` / `full_chunk` 的总体、逐步、逐回合mean/p95 |
| `predictions.json` | 各锚点反归一化后的完整动作块，前10步即执行窗口 |

ACT eval使用零VAE隐变量，不需要像扩散策略那样重复多个噪声种子。这里衡量录制观测条件下的动作标签误差，不将预测反馈为下一帧观测。

## RM75B 观测离线诊断

从原始 `outputs/deploy/rm75b` 观测重新转换；已有DP适配目录绑定其归一化和历史格式，应为ACT创建独立目录：

```bash
ADAPTED=outputs/deploy/rm75b_act_adapted
uv run --locked --extra training python -m scripts.convert_rm75b_observations \
  --config-path scripts/config/umi/act_handumi_tcp_train.yaml \
  --checkpoint "$MODEL" \
  --input outputs/deploy/rm75b --output "$ADAPTED"
```

转换器校验YAML和checkpoint，取每个请求最后一帧，保存七维原始状态、checkpoint归一化结果和图像预处理约定。原始图像保留，评估时执行中心裁剪和面积缩放。对1920×1080原图，先裁为1920×1072（顶部起点4），再缩为240×134。

```bash
uv run --locked --extra training --extra matplotlib-dep --extra plotly-dep \
  python -m scripts.eval_rm75b_observations \
  --config-path scripts/config/umi/act_handumi_tcp_train.yaml --checkpoint "$MODEL" \
  --input "$ADAPTED" --output-dir outputs/eval/rm75b_act_10

uv run --locked --extra training --extra matplotlib-dep --extra plotly-dep \
  python -m scripts.eval_rm75b_observations \
  --config-path scripts/config/umi/act_handumi_tcp_train.yaml --checkpoint "$MODEL" \
  --input "$ADAPTED" --output-dir outputs/eval/rm75b_act_50 --full-horizon
```

默认展示当前帧起的10步，完整模式展示50步。各请求独立重置模型和处理器，预测不跨请求进入动作队列。处理器输出回合参考系中的动作，绘图只应用一次episode→base变换。

输出 `summary.json`、`predictions.json`，以及每组观测的 `tcp_predictions.html` 和 `tcp_predictions.png`。HTML内嵌绘图库，可离线打开。目标点来自 `target.txt`，仅用于计算base坐标下的距离，不作为模型输入。录制数据没有未来动作标签，这些距离和图表用于诊断，不能作为模仿误差或闭环任务成功率。

## 短程验收

短程验收时，直接在 `scripts/config/umi/act_handumi_tcp_train.yaml` 中将 `steps/eval_steps/save_freq` 改为2、每卡batch改为2、workers改为0、`max_eval_samples` 改为4、关闭Trackio。使用训练脚本启动，再按续训命令加 `--steps=4` 恢复到第4步，最后运行两类离线评估。验收后按上表恢复正式训练参数。

验收检查双卡启动、有限loss、checkpoint保存加载、划分互斥、10/50步形状及JSON/HTML/PNG产物。此短程模型用于验证链路；正式训练仍使用30000步配置。
