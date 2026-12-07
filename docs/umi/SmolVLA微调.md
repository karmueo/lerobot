# HandUMI 数据集 SmolVLA 微调

使用 `lerobot/smolvla_base` 微调单路腕部图像、七维 TCP 状态和动作。默认冻结视觉语言模型，训练动作专家及投影层；正式配置使用双 RTX 5090、BF16，有效 batch 为32。本流程不控制机器人，不自动上传模型。

## 1. 数据与模型约定

在仓库根目录执行本文命令：

```bash
cd /home/scl/work/lerobot
uv sync --locked --extra training --extra smolvla
```

默认数据目录为 `data/handumi_data/umi-demo-tcp-native-episode`，含251回合、65,306帧、30 fps及任务文本 `Pick and place`。随机按回合留出26回合、6,757帧，训练225回合、58,549帧，划分种子1000。实际使用的回合保存在训练输出及checkpoint的 `split_manifest.json` 中。

状态和动作均为 `[x,y,z,rx,ry,rz,gripper]`：位置为米，旋转为旋转向量、单位弧度，夹爪为0～1。位姿相对**本回合首帧TCP**，表示该固定坐标系中的目标，不能逐帧累加。`meta/fastumi.json` 必须声明 `pose_frame=episode_start_tcp` 和对应单位；`native-current` 使用桌面坐标系，不能直接替换。

本版保留1920×1080原视频，模型按官方方式等比例缩放、补边至512×512。不额外裁剪、去畸变或增加图像增强。相比ACT使用的240×134版本，输入保留更多视觉细节；两版不是相同像素输入，不能把效果差异完全归因于模型。

配置通过 `policy.path` 加载基础权重，固定revision为 `d9f33c94a60fb382c90dea2164c96845bd955e28`。**仅设置 `policy.type=smolvla` 不等于微调已有策略。** 基础配置原有六维状态及三路相机，必须用 `input_features: null` 清空，再按本数据推断；`front` 映射为 `camera1`，不伪造其余相机。状态、动作在网络内部补齐到32维，真实输出仍为七维。

任务文本会补换行后分词；状态和动作使用本数据的MEAN_STD统计。首次微调覆盖基础模型的统计，续训和评估恢复checkpoint保存的统计。保持 `adapt_to_pi_aloha=false`、`use_delta_joint_actions_aloha=false`，不对TCP数据应用Aloha关节变换。

## 2. 先运行短跑

```bash
bash scripts/train_smolvla_handumi_tcp.sh \
  --config_path scripts/config/umi/smolvla_handumi_tcp_smoke.yaml
```

脚本只接受 `--config_path <文件>` 或 `--config_path=<文件>`，也支持从仓库外传入配置路径。配置文件按调用目录解析，YAML中的数据相对路径按仓库根目录解析。输出目录为 `outputs/train/smolvla_handumi_tcp_smoke_<纳秒时间戳>`，以终端显示的 `Output dir` 为准。

| 参数 | 短跑 | 正式 | 含义 |
| --- | --- | --- | --- |
| `gpu_ids` | `[0,1]` | `[0,1]` | 机器GPU编号，公共启动器设置可见设备并启动两进程 |
| `accelerator.mixed_precision` | `bf16` | `bf16` | 实际训练精度入口，不使用 `policy.use_amp` 控制 |
| `batch_size` | 8 | 8 | 每卡微批次 |
| `accelerator.gradient_accumulation.steps` | 2 | 2 | 累积两微批次，有效batch=8×2卡×2=32 |
| `steps` | 200 | 60,000 | **按微批次计数**，分别对应100和30,000次优化器更新 |
| `policy.scheduler_warmup_steps` | 20 | 2,000 | 分别预热10和1,000次优化器更新 |
| `policy.scheduler_decay_steps` | 200 | 60,000 | 与微批次总预算一致，峰值学习率1e-4、末值2.5e-6 |
| `eval_steps` / `save_freq` | 100 | 2,000 | 每50/1,000次优化器更新验证、保存 |
| `max_eval_samples` | 128 | 0 | 短跑限制验证帧数；0表示完整留出集 |
| `policy.chunk_size` / `n_action_steps` | 50 / 10 | 50 / 10 | 预测50步、执行窗口取前10步，均从当前帧开始 |
| `policy.num_steps` | 10 | 10 | 动作采样的Flow Matching积分步数 |

每个输出目录包含日志、回合划分、`evaluation_protocol.json` 及checkpoint。`best` 按固定验证协议下的Flow Matching loss选择；`last` 用于续训。二者可能指向相同step。模型目录含权重、配置、分词器、前后处理器及归一化统计；同级 `training_state` 含优化器、调度器、随机状态等。

短跑通过标准：真实视频和任务文本参与前反向；训练、验证loss有限；动作专家或状态投影确实更新、冻结VLM权重不变；checkpoint可严格重载并输出 `[B,50,7]`；恢复训练能继续更新。短跑不设置精度门槛。

本机已缓存SmolVLA及依赖的SmolVLM配置、权重、分词器。如需禁止联网，可在运行命令前添加 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`；新机器应先联网准备这些资产。外层checkpoint加载的 `local_files_only` 不会自动传递给内部SmolVLM加载。

保持 `policy.use_cache=true`。本实现逐步去噪依赖前缀KV缓存，关闭缓存不能作为兼容性绕过。本次同时修复了两项跑通所需的公共逻辑：YAML中的显式null覆盖不再被忽略；每次去噪后按绝对前缀长度裁剪缓存，防止交叉注意力层的前缀被清空。

## 3. 正式微调与恢复

```bash
bash scripts/train_smolvla_handumi_tcp.sh \
  --config_path scripts/config/umi/smolvla_handumi_tcp_train.yaml
```

正式输出目录为 `outputs/train/smolvla_handumi_tcp_<纳秒时间戳>`。本次交付只执行短跑，正式命令由用户按需启动。短跑与正式配置有不同的验证帧数和调度计划，必须分别新开运行，不把短跑的best接入正式选优。

恢复中断的正式训练时，保留完整 `last` checkpoint，直接使用底层训练入口；不要使用会生成新输出目录的shell启动器，也不要再传 `policy.path`：

```bash
smolvla_run=outputs/train/替换为实际正式训练目录
CUDA_VISIBLE_DEVICES=0,1 uv run --locked --extra training --extra smolvla \
  python -m torch.distributed.run --standalone --nproc-per-node=2 .venv/bin/lerobot-train \
  --config_path="$smolvla_run/checkpoints/last/pretrained_model/train_config.json" \
  --resume=true
```

保持原GPU拓扑、每卡batch、累积次数、精度、划分和验证协议。短跑验收中，将同一命令的目录换为短跑目录，额外传 `--steps=204`，即可在原200微步上继续4微步，也就是两次优化器更新。短跑已显式固定200步衰减周期，不修改该调度字段。

显存不足时，新实验可将每卡batch按8→4→2→1减半，同时将累积次数按2→4→8→16加倍，保持有效batch为32。同步按新累积次数换算 `steps`、预热、衰减、验证和保存间隔，保留相同的优化器更新预算。更改这些条件应新建实验；不要绕过恢复时的协议检查。

## 4. TCP物理误差评估

替换为实际训练目录，为每次评估选择新的输出目录：

```bash
smolvla_run=outputs/train/替换为实际训练目录
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run --locked --extra training --extra smolvla python scripts/eval_smolvla_handumi_tcp.py \
  --checkpoint "$smolvla_run/checkpoints/last" \
  --output-dir outputs/eval/smolvla_handumi_last \
  --device cuda:0 --batch-size 8 --num-workers 4
```

`--checkpoint` 也接受 `checkpoints/best`、具体step目录或其 `pretrained_model`。评估只读取保存的验证回合、映射、模型和处理器统计，拒绝缺失统计、错误单位、训练验证回合重叠以及补帧窗口，不修改数据或模型。

默认26回合各取8个完整50步窗口，共208个窗口；种子0、1、2各预测一次，共624条完整预测。每条预测同时报告前10步和完整50步误差，不分别重新采样。SmolVLA时间偏移为0…49，没有DP窗口中的历史位置偏移。

| 输出 | 内容 |
| --- | --- |
| `results.json` | `action_errors.executed`、`full_chunk`，各含整体、逐种子、逐回合及逐步mean/p95 |
| `predictions.json` | 按种子、回合、全局锚点记录反归一化后的完整七维预测 |
| `manifest.json` | checkpoint、处理器与数据元信息摘要，验证回合、窗口、种子、batch、精度及采样步数 |

位置指标为XYZ欧氏距离（米）；旋转为SO(3)测地角（弧度）；夹爪为0～1尺度的绝对误差。汇总所有种子，不选择表现最好的种子。相同设备、批次划分与配置下固定随机流复现结果；改变batch或硬件后不要假定采样逐位一致。

这些是固定观测下的开环轨迹误差，不是闭环成功率。训练验证loss是Flow Matching目标，不能直接与ACT的L1或DP的去噪loss比较。训练期间仍按loss选择best；可分别评估best和last，再综合物理误差判断。

## 5. 本机短跑记录

2026-11-13在双RTX 5090上完成，使用本节上述配置。模型共450,046,176个参数，其中99,880,992个可训练；未启动正式长训练。

训练目录：

```text
outputs/train/smolvla_handumi_tcp_smoke_2026-11-13_20-44-27_502100493
```

| 验收项 | 实测结果 |
| --- | --- |
| 双卡训练 | 200微步、100次优化器更新，训练循环约51秒，不含进程和模型初始化 |
| 验证loss | 微步100：0.4377；微步200：0.39597315，均为固定种子下最多128验证帧的Flow Matching loss |
| 参数更新 | 冻结VLM的345项权重与基础模型完全一致；状态投影权重最大绝对变化约0.00329326 |
| 显存 | 训练日志 `mem_gb` 约2.72 GiB，口径是PyTorch分配峰值的日志统计，不是整卡占用 |
| 恢复 | 从微步200恢复至204；优化器计数100→102，调度器 `last_epoch` 200→204 |
| 严格重载及预测 | 最终 `000204` checkpoint，26回合、208窗口、3种子，624条有限的50×7预测 |
| 重复评估 | 相同设备、batch、种子重复完整评估，结果、预测和清单逐字节一致 |
| 回归检查 | 68项相关pytest通过；shell语法、Ruff及本次生产代码的定向Mypy通过 |

最终last位于 `checkpoints/000204`，按验证loss选择的best位于 `checkpoints/000200`。以下物理指标来自续训后的last，单位及聚合口径与第4节一致：

| 指标 | 前10步 mean / p95 | 完整50步 mean / p95 |
| --- | --- | --- |
| 位置误差（m） | 0.039443 / 0.080629 | 0.087463 / 0.194682 |
| 旋转误差（rad） | 0.083085 / 0.163101 | 0.176754 / 0.412077 |
| 夹爪绝对误差 | 0.112666 / 0.276309 | 0.121353 / 0.293956 |

评估结果为 `outputs/eval/smolvla_handumi_smoke_204/`，重复结果为同级 `smolvla_handumi_smoke_204_repeat/`；训练目录的 `smoke_audit.json` 保存参数冻结、更新计数及复现摘要。短跑及续训合计只训练了约0.056个数据epoch，以上指标不代表充分训练后的效果。

执行了仓库要求的 `pre-commit run mypy --all-files`，结果仍有4个本次未修改文件中的21项既有错误，集中在Diffusion导出和 `src/lerobot/export/`。本次生产代码定向检查通过。完整训练、续训、评估、测试及类型检查日志保存在 `outputs/validation/smolvla_handumi/`；测试时使用 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 隔离系统ROS注入的不兼容pytest插件。
