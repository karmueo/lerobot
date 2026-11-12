# UMI 数据训练 Diffusion Policy（SE(3) 相对位姿）

本文说明如何用 FastUMI 转换得到的 LeRobot 数据集训练 Diffusion Policy（DP），并按 UMI 的做法开启 SE(3) 相对位姿。文中还整理了各参数的含义和调参建议。

## 双参考系 HandUMI 配置

`use_relative_pose=true` 使用每帧十四维状态：先放回合首帧 TCP 参考系下的 `[xyz, rotvec, gripper]`，再放相对窗口末帧 TCP 的同样七维。夹爪值复制到两部分；当前帧相对自身的六维位姿精确为零。原始 state/action 接口仍为七维，均需预先转换到回合首帧参考系，位置单位米、旋转向量单位弧度。

```bash
scripts/train_dp_handumi_tcp.sh \
  --config_path scripts/config/umi/dp_handumi_tcp_dual_reference_train.yaml
```

新配置使用 `umi-demo-tcp-dp-240_134` 数据集，保留基准的前置图像及颜色增强，真实观测窗口为 `t-1、t`。模型状态形状为 `(B, 2, 14)`，图像为 `(B, 2, 3, 134, 240)`。动作监督为 `t-1…t+14`，取 `t…t+7` 执行；七维相对动作以生成动作块时的 TCP 为锚点，后处理还原到回合参考系。

该配置默认开启部署观测回放，启动前需准备 `outputs/deploy/rm75b` 中的真实两帧记录，格式见第 7 节。

旧十维相对位姿检查点及统计量必须重新训练。旧 `native_current` YAML 仍保留，但其 table 坐标数据不满足新模式；训练会拒绝该参考系，请改用上述配置或回合首帧坐标数据。`use_relative_pose=false` 的模式不变。

## 1. 前提条件

数据集需要满足：

| 项目 | 要求 |
|---|---|
| 格式 | LeRobot v3 数据集（包含 `meta/info.json`、`data/`、`videos/`） |
| `observation.state` | 7 维 `[x, y, z, rx, ry, rz, gripper]`，位置单位为米，旋转用轴角表示（单位为弧度） |
| `action` | 布局和 `observation.state` 相同，都是绝对位姿 |
| 图像 | 例如 `observation.images.front`，224×224 |

可以用下面的命令确认数据集的维度和帧数：

```bash
cat <数据集root>/meta/info.json
```

状态向量里，每个位姿组占 6 维（xyz + 轴角）。`relative_pose_state_starts` 指定每个位姿组的起始下标。单臂、位姿在最前面时，写 `'[0]'`。

## 2. 训练命令

双卡，每张卡 batch 128，约 120 个 epoch：

```bash
uv run torchrun --nproc-per-node=2 $(uv run which lerobot-train) \
  --dataset.repo_id=scl/jingbao \
  --dataset.root=/home/scl/work/UMI/FastUMI_Data/dataset/processed/lerobot_jingbao/lerobot \
  --policy.type=diffusion \
  --policy.use_relative_pose=true \
  --policy.relative_pose_state_starts='[0]' \
  --policy.n_obs_steps=2 \
  --policy.horizon=16 \
  --policy.n_action_steps=8 \
  --policy.drop_n_last_frames=7 \
  --policy.resize_shape='[224,224]' \
  --policy.crop_ratio=0.95 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/dp_umi_v2 \
  --job_name=dp_umi_v2 \
  --batch_size=128 \
  --steps=18500 \
  --save_freq=0 \
  --trackio.disable_artifact=true
```

单卡训练时，把开头换成 `uv run lerobot-train`，其余参数不变。

### 2.1 使用配置文件调整 DP 模型

从仓库根目录执行训练命令时，可以加入以下参数，加载 [dp_fastumi_config.json](./dp_fastumi_config.json)：

```bash
--config_path=docs/umi/dp_fastumi_config.json \
```

该文件将 U-Net 通道数设为 `[256, 512, 1024]`，并使用 DDIM、50 个训练扩散时间步和 16 个推理去噪步。它只配置这些策略参数，上面的数据集、相对位姿、时序和训练参数仍需保留。`--config_path` 中的相对路径以执行命令时所在的目录为准；从其他目录启动时，可改用配置文件的绝对路径。

### 2.2 如何算出 `--steps`

```
总 batch  = batch_size × GPU 数 × 梯度累积步数
epoch 数  = steps × 总 batch / 数据集总帧数
steps     = 目标 epoch 数 × 数据集总帧数 / 总 batch
```

例如 38848 帧，双卡，每卡 batch 128，目标 120 个 epoch：120 × 38848 / 256 ≈ 18200，取 18500。

训练日志中的 `epch:` 字段就是当前已训练的 epoch 数，可以用来核对。

### 2.3 训练输出

```
outputs/train/<job>/
└── checkpoints/
│   ├── 018500/
│   │   ├── pretrained_model/   # 推理用：模型权重、config、前后处理器（含归一化统计量）
│   │   └── training_state/     # 续训用：优化器、调度器、随机数状态
│   └── last -> 018500          # 软链接，指向最新的 checkpoint
```

- 如果 `--output_dir` 已经存在，训练会直接报错。每次训练要换一个新目录；或者加 `--resume=true`，接着上次的进度继续训练。
- 训练日志默认关闭。加 `--trackio.enable=true` 开启本地记录，可用 `uv run trackio show --project lerobot` 查看。

## 3. 参数说明与调参建议

### 3.1 数据集

| 参数 | 本例取值 | 含义 | 调参建议 |
|---|---|---|---|
| `--dataset.repo_id` | `scl/jingbao` | 数据集名称。数据在本地时只起标识作用 | 随意命名，但要和数据集内容对应 |
| `--dataset.root` | 本地路径 | 数据集根目录，也就是包含 `meta/` 的那一层 | — |
| `--dataset.eval_split` | 不设（0） | 每个任务留出的回合比例，取最后若干个回合，用作验证集 | 调参阶段建议设 `0.1`；确定参数后，最终模型去掉此项，用全部数据训练 |
| `--dataset.image_transforms.enable` | 不设（false） | 训练时随机调整亮度、对比度、饱和度、色调、锐度，并做小幅仿射变换 | 数据少，或实机光照和采集时不同时，建议设为 `true`，可以缓解过拟合 |

### 3.2 相对位姿（UMI 方式）

| 参数 | 本例取值 | 含义 | 调参建议 |
|---|---|---|---|
| `--policy.use_relative_pose` | `true` | 状态拼接回合首帧参考系七维与当前 TCP 相对七维，得到十四维；相对动作使用七维旋转向量。推理后处理器还原到回合首帧参考系 | UMI 类数据（位姿在采集起点坐标系下）建议开启 |
| `--policy.relative_pose_state_starts` | `'[0]'` | `observation.state` 中各个位姿组的起始下标 | 单臂写 `'[0]'`；双臂例如 `'[0,7]'`，按实际布局填写 |
| `--policy.relative_pose_action_starts` | 不设 | `action` 中各个位姿组的起始下标。不设时和 state 相同 | 只有 action 布局和 state 不同时才需要设置 |
| `--policy.relative_pose_stats_stride` | 不设（1） | 训练前在相对空间重新计算归一化统计量时，每隔多少帧采样一次 | 数据量很大、统计耗时太长时，可以设为 `5`～`10` |

### 3.3 时序结构

| 参数 | 本例取值 | 含义 | 调参建议 |
|---|---|---|---|
| `--policy.n_obs_steps` | `2` | 输入几帧观测（当前帧加上前 1 帧） | UMI 和 DP 论文都用 2，一般不用改 |
| `--policy.horizon` | `16` | 每次预测的动作序列长度，从第一帧观测开始计 | 需要是 8 的倍数，因为 U-Net 会下采样 3 次。常用 16 |
| `--policy.n_action_steps` | `8` | 每次推理后实际执行多少步，必须满足 ≤ `horizon - n_obs_steps + 1` | 越大动作越连贯，但对扰动反应越慢。30 fps 时 8 步约 0.27 秒。机器人控制频率较低时，可以对应减小 |
| `--policy.drop_n_last_frames` | `7` | 每个回合末尾不作为训练起点的帧数，避免动作块大量补齐 | 取 `horizon - n_action_steps - n_obs_steps + 1`，本例为 7；改了前面三个参数时要同步修改 |

### 3.4 图像

| 参数 | 本例取值 | 含义 | 调参建议 |
|---|---|---|---|
| `--policy.resize_shape` | `'[224,224]'` | 输入图像先缩放到这个尺寸 | 和数据集图像尺寸一致时，相当于不缩放 |
| `--policy.crop_ratio` | `0.95` | 训练时随机裁剪（这里是 212×212），推理时中心裁剪 | 0.9～0.95。值越小增强越强，但边缘信息丢得越多 |
| `--policy.vision_backbone` | 默认 `resnet18` | 视觉编码器，使用 ImageNet 预训练权重 | 数据少时保持 resnet18 即可 |

### 3.5 优化与训练规模

| 参数 | 本例取值 | 含义 | 调参建议 |
|---|---|---|---|
| `--batch_size` | `128` | **每张卡**的 batch 大小 | 5090（32GB）上，每卡 128 实测约用 10.4GB 显存。每卡 192 也能放下，256 有 OOM 风险 |
| `--steps` | `18500` | 总优化步数。学习率按余弦曲线在这些步内衰减到 0 | 按 2.2 节的公式从目标 epoch 数换算。见第 4 节的经验数据 |
| `--policy.optimizer_lr` | 默认 `1e-4` | 学习率 | **注意**：默认会使用 policy 自带的训练预设，`--optimizer.lr` 会被覆盖、不起作用，所以改学习率要用这个参数。把总 batch 加大好几倍时，可以试 `2e-4` |
| `--policy.scheduler_warmup_steps` | 默认 `500` | 学习率预热步数 | 一般不用改 |
| `--save_freq` | `0` | 每隔多少步保存一次 checkpoint。设为 0 时只在最后保存一次 | 调参阶段建议设 `2000`，以便比较不同步数的效果；正式训练可以设为 0，或设得比较稀疏 |
| `--eval_steps` | 不设（0） | 每隔多少步在验证集上计算一次 `eval_loss`。需要先设 `eval_split` | 调参阶段建议设 `1000` |
| `--num_workers` | 默认 `4` | 每张卡的数据加载进程数 | 如果日志中 `data_s` 明显偏大，说明数据加载拖慢了训练，可以调大 |
| `--accelerator.mixed_precision` | 默认 `no` | 混合精度 | 可以试 `bf16` 来提速和省显存，但需要先确认 loss 曲线正常 |

### 3.6 其他

| 参数 | 本例取值 | 含义 |
|---|---|---|
| `--policy.device` | `cuda` | 训练设备。多卡训练时由 torchrun 自动分配 |
| `--policy.push_to_hub` | `false` | 不上传到 Hugging Face Hub |
| `--output_dir` / `--job_name` | — | 输出目录和任务名，`job_name` 用于生成 Trackio 运行名称 |
| `--trackio.disable_artifact` | `true` | 不把 checkpoint 作为 Trackio artifact 保存，避免重复占用磁盘 |

## 4. 经验数据（jingbao 数据集，127 个回合，38848 帧）

两张 RTX 5090，每卡 batch 128，18500 步，吞吐约 2000 样本/秒，用时约 40 分钟。

`dp_umi_v2` 的设置为 `eval_split=0.1`，即用 114 个回合训练、留出 13 个回合验证：

| 步数（epoch） | 1K（7） | 2K（15） | 6K（45） | 10K（74） | 14K（104） | 18K（134） |
|---|---|---|---|---|---|---|
| 训练 loss | 0.022 | 0.013 | ~0.008 | ~0.006 | ~0.004 | 0.003 |
| eval_loss | 0.021 | **0.016** | 0.023 | 0.031 | 0.042 | 0.053 |

最终 checkpoint 的离线动作误差，取 8 步动作块的末步：

| | 训练回合 | 留出回合 | 原地不动作为对照 |
|---|---|---|---|
| 位置误差 | 2.7 mm | 10.1 mm | ~26 mm |
| 旋转误差 | 0.47° | 1.68° | ~2.5° |

结论：数据量较少时，训练 100 多个 epoch 会明显过拟合。eval_loss 在约 15 个 epoch 时最低，之后持续上升；留出回合上的误差约为训练回合的 4 倍。

需要说明的是，Diffusion Policy 的 eval_loss 和实机成功率的相关性比较弱，原论文中也有过验证 loss 上升、成功率仍在提高的情况。因此 eval_loss 只能作为参考，最终还是以实机测试为准。

## 5. 推荐的调参流程

1. **调参阶段**：设 `--dataset.eval_split=0.1 --eval_steps=1000 --save_freq=2000`，开启 `--dataset.image_transforms.enable=true`。训练完成后，在留出回合上逐个评估 checkpoint，找出误差最小的步数范围。
2. **正式训练**：去掉 `eval_split`，用全部回合训练，`--steps` 按上一步找到的 epoch 数换算。
3. **实机验证**：用 `checkpoints/last/pretrained_model` 部署。如果有多个候选 checkpoint，都在实机上对比一下。
4. **数据优先**：如果过拟合明显，增加采集回合数（UMI 类任务通常需要几百个回合），效果通常比调任何超参数都好。

## 6. 常见问题

- **`output_dir` 已存在而报错**：换一个新的输出目录，或者加 `--resume=true`，接着上次的进度继续训练。
- **改了 `--optimizer.lr` 但学习率没变**：要改用 `--policy.optimizer_lr`，见 3.5 节。
- **多卡时学习率和步数会不会自动调整**：不会。总 batch 等于每卡 batch 乘以 GPU 数，`--steps` 需要按 2.1 节的公式重新计算。

## 7. 训练期间回放回合首帧参考系的实机观测

对于单臂、单相机、原始 7 维 TCP 的 `episode_start_tcp` 双参考系 Diffusion，串行和真实历史模式均支持部署观测回放。以下配置已包含在 `dp_handumi_tcp_dual_reference_train.yaml` 中：

```yaml
deploy_test:
  enable: true
  test_data: outputs/deploy/rm75b
  test_steps: 1000
```

准备好下述实机记录后，使用真实两帧配置启动：

```bash
bash scripts/train_dp_handumi_tcp.sh --config_path scripts/config/umi/dp_handumi_tcp_dual_reference_train.yaml
```

上述双参考系配置默认开启测试（`deploy_test.enable: true`）。相对数据路径从仓库根目录解析。
每个实机执行目录需包含 `target.txt`（如 `x=0.317403, y=0.062989, z=0.012430`，单位为米）、
`manifest.json` 和 `inference_inputs/<样本>/observation.json` 及其引用的图像。
启动时校验并固定全部样本；每隔 `test_steps` 步和训练最后一步，按部署记录的去噪步数及种子重新推理。
测试使用当前训练权重；配置了 EMA 时额外测试 EMA，两套权重共享相同噪声序列。

Trackio 横轴为训练步数，指标位于 `eval/deploy_test/{live|ema}/{overall|执行目录名}/`：

| 指标 | 含义 |
|---|---|
| `endpoint_distance_m` | 动作块末步 TCP 到目标的平均距离，越低越接近 |
| `progress_m` | 当前距离减去末步距离的均值，正值表示接近，负值表示远离 |
| `approach_ratio` | 末步比当前 TCP 更接近目标的观测比例，范围为 0～1 |
| `count` | 参与统计的观测数量；总体按每条观测等权统计 |

报告保存在本次训练输出的 `deploy_test/step_<训练步数>/summary.json` 和 `predictions.json`。
逐条结果包含目标、当前 TCP、预测 TCP 的 base 坐标、全部执行步的距离和接近判断；关闭 Trackio 仍会生成报告。
测试会使用观测中的 `anchor` 将后处理动作转换到 base 坐标系，再与 `target.txt` 比较。

这是固定真实观测上的离线诊断，不连接机器人，也不代表闭环抓取成功率；不改变现有验证损失和 best 检查点选择。
支持单卡和 DDP，不支持分片训练；部署记录必须提供 `episode_start_tcp` 状态，旧 `current_tcp` 记录不适用于双参考系输入。


### 双参考系两帧配置的距离评估

`dp_handumi_tcp_dual_reference_train.yaml` 已包含 `deploy_test`，默认 `enable: true`，每 `test_steps: 1000` 步及最终步评估普通权重和 EMA 权重。`test_data` 默认 `outputs/deploy/rm75b`，可指定一个执行目录或包含多个执行目录的父目录。

真实两帧模式要求 `manifest.json` 的 `policy.captured_frames: 2`，以及每条 `observation.json` 的 `captured_frames: 2`、按 `t-1、t` 排列的两张 `images` 和两行七维 `states`。两处 `pose_reference` 均须为 `episode_start_tcp`；`anchor` 为回合参考系到机器人基座的变换，`capture_tcp` 为当前帧 TCP 的基座位姿。图像应与训练原始输入一致（本配置宽 240、高 134），缺帧或参考系不匹配会在训练开始前报错。单帧串行模式仍要求 `captured_frames: 1`。

各执行目录仍需 `target.txt`（基座系目标 xyz，单位米）、`manifest.json` 和 `inference_inputs`。评估记录终点距离、接近量和接近比例，输出位置及 Trackio 指标与上文相同，不参与 best 检查点选择。
