# UMI ACT 关节角训练与离线评估

## 目录

- [1 安装训练依赖](#sec-1)
- [2 数据转换](#sec-2)
  - [2.1 原始采集数据转换](#sec-2-1)
  - [2.2 多次采集的数据合并](#sec-2-2)
- [3 训练](#sec-3)
  - [3.1 从头多卡训练](#sec-3-1)
  - [3.2 微调已有模型](#sec-3-2)
  - [3.3 查看训练曲线](#sec-3-3)
  - [3.4 查看训练结果及检查点](#sec-3-4)
  - [3.5 恢复中断的训练](#sec-3-5)
- [4 离线评估](#sec-4)
  - [4.1 运行离线评估](#sec-4-1)
  - [4.2 查看评估结果](#sec-4-2)
- [5 部署双帧模型时的输入要求](#sec-5)
- [附录](#appendix)
  - [表格名录](#table-index)

在仓库根目录用 Bash 操作。安装依赖后，按手头的数据和模型选择起点。训练会保存检查点，离线评估会报告各关节的预测误差。

- **只有原始录制**  先[转换数据](#sec-2)，再[从头训练](#sec-3-1)。
- **已有 LeRobot 数据集**  多次采集可先[合并数据](#sec-2-2)，单份数据可直接[从头训练](#sec-3-1)。有检查点时，可选择[微调](#sec-3-2)、[续训](#sec-3-5)或用原数据[离线评估](#sec-4)。
- **环境**  使用本仓库的 [LeRobot 0.7.1](../../pyproject.toml)、Python 3.12+、uv、GNU Coreutils 和 [FFmpeg](../source/installation.mdx#L74)。双卡示例使用两张 RTX 5090，需能写入 `.venv` 和 `outputs/train/`。转换时还需能写入原始目录的上级目录（录制锁）和输出目录的上级目录。[转换入口](../../scripts/convert_umi_record_to_lerobot.py)
- **数据**  准备可读的 LeRobot v3.0 UMI 数据目录，包含 `meta/` 和 `data/`。使用外部视频时还需 `videos/`。
- **关节定义**  状态和动作的前 7 维均为 `joint1.pos` 至 `joint7.pos`，单位为弧度。第 2 节使用当前帧实测关节角作为状态。逆运动学（IK）示教数据使用当前帧和下一帧的绝对关节目标分别作为状态和动作。若含右夹爪，第 8 维为归一化开度，特征定义和统计量须与维度一致。[评估校验](../../scripts/eval_act_handumi_joints.py)

<a id="sec-1"></a>

## 1 安装训练依赖

`uv sync` 默认移除项目环境中多余的包。以下选项按本机 uv 0.12.0 的内置帮助整理，依赖版本见 [uv.lock](../../uv.lock)。

```bash
# 安装数据读取、训练和 Trackio 所需依赖
uv sync \
  --locked \
  --extra training
```

<a id="table-1"></a>

表 1 uv sync 与 uv run 常用参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--locked` | 检查锁文件，缺失或过期时报错 | 行为控制 | 默认允许更新，传入后禁止更新 |
| `--extra` | 安装可选依赖 | 输入值 | 默认不选额外依赖，可多次传入组名，本例用 [`training`](../../pyproject.toml#L137) |

<details>
<summary>uv sync 专用选项和两个子命令的其余通用选项</summary>

<a id="table-2"></a>

表 2 uv sync 专用参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--output-format` | 选择结果格式 | 输出格式 | `text` 或 `json`，默认 `text` |
| `--inexact` | 保留不冲突的额外包 | 行为控制 | 关闭，传入启用 |
| `--no-install-project` | 跳过项目本身，保留其依赖 | 行为控制 | 关闭，传入启用 |
| `--no-install-workspace` | 跳过工作区成员，保留其依赖 | 行为控制 | 关闭，传入启用 |
| `--no-install-local` | 跳过本地路径包、项目和工作区成员 | 行为控制 | 关闭，传入启用 |
| `--no-install-package` | 跳过指定包 | 输入值 | 默认不跳过，包名，可重复 |
| `--dry-run` | 仅显示拟执行的变更 | 行为控制 | 关闭，传入启用 |
| `--script` | 按脚本内联依赖同步 | 输入文件 | 默认使用项目，传入脚本路径 |
| `--check` | 只检查环境是否同步，过期时返回失败 | 行为控制 | 关闭，传入启用 |

<a id="table-3"></a>

表 3 uv sync 与 uv run 通用参数（续表 1）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--all-extras` | 选取全部可选依赖 | 行为控制 | 关闭，传入启用 |
| `--no-extra` | 从全部可选依赖中排除 | 输入值 | 默认不排除，组名，可重复 |
| `--no-dev` | 排除开发依赖组 | 行为控制 | 默认遵循项目设置，等同 `--no-group dev` |
| `--only-dev` | 只装开发组 | 行为控制 | 默认关闭，等同 `--only-group dev` |
| `--group` | 增加依赖组 | 输入值 | 默认按项目配置，组名，可重复 |
| `--no-group` | 排除依赖组 | 输入值 | 默认不排除，组名，可重复 |
| `--no-default-groups` | 忽略默认依赖组 | 行为控制 | 关闭，传入启用 |
| `--only-group` | 仅安装指定组，跳过项目及其依赖 | 输入值 | 默认不限制，组名，可重复 |
| `--all-groups` | 包括全部依赖组 | 行为控制 | 关闭，传入启用 |
| `--no-editable` | 改用非可编辑安装 | 行为控制 | 关闭，传入启用 |
| `--no-editable-package` | 对指定包禁用可编辑安装 | 输入值 | 默认不指定，包名 |
| `--active` | 优先使用已激活的环境 | 行为控制 | 默认优先项目环境，传入切换 |
| `--frozen` | 直接使用已有锁文件，不检查是否过期 | 行为控制 | 关闭，传入启用 |
| `--all-packages` | 包括所有工作区成员 | 行为控制 | 关闭，传入启用 |
| `--package` | 选择工作区成员 | 输入值 | 默认当前项目，传入成员名 |
| `--python-platform` | 指定目标平台 | 输入值 | 默认当前平台，平台名或目标三元组，如 `linux` |
| `--index` | 增加优先索引 | 输入值 | 默认按配置，索引地址，可重复 |
| `--default-index` | 设置默认索引 | 输入值 | 默认 PyPI，索引地址 |
| `-i`、`--index-url` | 指定默认索引（旧选项） | 输入值 | 默认 PyPI，索引地址 |
| `--extra-index-url` | 增加索引（旧选项） | 输入值 | 默认不增加，索引地址，可重复 |
| `-f`、`--find-links` | 指定额外包来源 | 输入目录或值 | 默认无，目录或网页地址 |
| `--no-index` | 禁用注册表索引 | 行为控制 | 关闭，传入启用 |
| `--index-strategy` | 选择跨索引查找策略 | 输入值 | 默认 `first-index`，可选 `unsafe-first-match`、`unsafe-best-match` |
| `--keyring-provider` | 指定凭据来源 | 输入值 | 默认 `disabled`，可选 `subprocess` |
| `-U`、`--upgrade` | 允许升级全部包 | 行为控制 | 默认优先锁定版本，传入放宽 |
| `-P`、`--upgrade-package` | 允许升级指定包 | 输入值 | 默认不指定，包名或版本约束 |
| `--upgrade-group` | 允许升级指定组 | 输入值 | 默认不指定，组名 |
| `--resolution` | 选择兼容版本 | 输入值 | 默认 `highest`，可选 `lowest`、`lowest-direct` |
| `--prerelease` | 选择预发布版本策略 | 输入值 | 默认 `if-necessary`（旧名 `if-necessary-or-explicit`），可选 `allow`、`disallow`、`explicit` |
| `--fork-strategy` | 选择跨平台版本策略 | 输入值 | 默认 `requires-python`，可选 `fewest` |
| `--exclude-newer` | 限制包的发布时间 | 输入值 | 默认不限，日期、时间戳或时长 |
| `--exclude-newer-package` | 按包限制发布时间 | 输入值 | 默认不限，`包名=时间` |
| `--no-sources` | 忽略 `tool.uv.sources` | 行为控制 | 关闭，传入启用 |
| `--no-sources-package` | 忽略指定包的来源覆盖 | 输入值 | 默认无，包名 |
| `--reinstall` | 强制重新安装 | 行为控制 | 关闭，传入启用 |
| `--reinstall-package` | 重装指定包 | 输入值 | 默认无，包名 |
| `--link-mode` | 选择缓存文件安装方式 | 输入值 | Linux 和 macOS 默认 `clone`，其他平台默认 `hardlink`，另支持 `copy`、`symlink` |
| `--compile-bytecode` | 安装后编译字节码 | 行为控制 | 关闭，传入启用 |
| `-C`、`--config-setting` | 传给构建后端 | 输入值 | 默认无，`键=值` |
| `--config-settings-package` | 按包配置构建后端 | 输入值 | 默认无，`包名:键=值` |
| `--no-build-isolation` | 使用当前环境构建 | 行为控制 | 关闭，传入启用 |
| `--no-build-isolation-package` | 仅取消指定包的构建隔离 | 输入值 | 默认无，包名 |
| `--no-build` | 禁止构建源码包 | 行为控制 | 关闭，传入启用 |
| `--no-build-package` | 禁止构建指定包 | 输入值 | 默认无，包名 |
| `--no-binary` | 从源码构建 | 行为控制 | 关闭，传入启用 |
| `--no-binary-package` | 从源码构建指定包 | 输入值 | 默认无，包名 |
| `-n`、`--no-cache` | 仅使用临时缓存 | 行为控制 | 关闭，传入启用 |
| `--cache-dir` | 设置持久缓存位置 | 输入兼输出目录 | Linux 默认 `$XDG_CACHE_HOME/uv` 或 `$HOME/.cache/uv`，接受目录路径 |
| `--refresh` | 重新检查全部缓存 | 行为控制 | 关闭，传入启用 |
| `--refresh-package` | 重新检查指定包的缓存 | 输入值 | 默认无，包名 |
| `-p`、`--python` | 选择解释器 | 输入值 | 默认自动匹配项目，接受版本、名称或路径 |
| `--managed-python` | 仅允许 uv 管理的 Python | 行为控制 | 关闭，传入启用 |
| `--no-managed-python` | 仅允许系统 Python | 行为控制 | 关闭，传入启用 |
| `--no-python-downloads` | 禁止自动下载 Python | 行为控制 | 关闭，传入启用 |
| `-q`、`--quiet` | 减少输出 | 行为控制 | 默认正常，可重复 |
| `-v`、`--verbose` | 增加输出 | 行为控制 | 默认正常，可重复 |
| `--color` | 控制终端颜色 | 输入值 | 默认 `auto`，可选 `always`、`never` |
| `--system-certs` | 使用系统证书库 | 行为控制 | 默认内置证书，传入切换 |
| `--offline` | 禁止 uv 联网 | 行为控制 | 关闭，传入启用 |
| `--allow-insecure-host` | 跳过指定主机的证书验证 | 输入值 | 默认不跳过，主机名或主机加端口 |
| `--no-progress` | 隐藏进度 | 行为控制 | 关闭，传入启用 |
| `--directory` | 切换工作目录 | 输入目录 | 默认当前目录，目录路径 |
| `--project` | 指定项目搜索起点 | 输入目录 | 默认按工作目录或脚本位置查找，目录路径 |
| `--config-file` | 指定 uv 配置 | 输入文件 | 默认自动查找，`uv.toml` 路径 |
| `--no-config` | 不自动读取配置文件 | 行为控制 | 关闭，传入启用 |
| `-h`、`--help` | 打印帮助 | 标准输出 | 默认关闭，传入显示 |

</details>

<a id="sec-2"></a>

## 2 数据转换

<a id="sec-2-1"></a>

### 2.1 原始采集数据转换

先退出 `umi_record record`。[转换脚本](../../scripts/convert_umi_record_to_lerobot.py)使用第 1 节的 Linux 环境，无需 ROS 2。

将示例路径换成实际录制目录和**尚不存在的输出目录**。录制目录应包含 `meta/info.json`，每个 `episodes/000000/` 形式的回合目录中应有 `samples.parquet` 和 `right_wrist.avi`。

```bash
# 并行转换原始回合，使用下一帧实测关节角和夹爪开度作为动作
uv run \
  --no-sync \
  python scripts/convert_umi_record_to_lerobot.py \
  data/handumi_data/raw/umi_teleop_record_20261215113200 \
  --output data/handumi_data/lerobot_umi_teleop_record_20261215113200
```

<details>
<summary>uv run 专用参数</summary>

<a id="table-4"></a>

表 4 uv run 专用参数（通用选项见表 1、表 3）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `COMMAND` | 指定入口，后续参数原样交给它 | 输入值 | 省略时显示可用命令，可传程序、脚本路径、URL 或 `-`（标准输入） |
| `ARGS ...` | 传递子命令参数 | 输入值 | 默认无，按入口解析 |
| `-m`、`--module` | 按 Python 模块名启动 | 行为控制 | 默认按命令或脚本启动，传入切换 |
| `--exact` | 移除多余包 | 行为控制 | 默认仅做必要同步，传入切换 |
| `--env-file` | 载入环境变量 | 输入文件 | 默认不额外指定，接受多个文件，后者优先 |
| `--no-env-file` | 禁止读取环境文件 | 行为控制 | 关闭，传入启用 |
| `-w`、`--with` | 临时增加依赖 | 输入值 | 默认无，包名或版本约束，可重复 |
| `--with-editable` | 临时增加可编辑依赖 | 输入目录 | 默认无，可编辑项目路径 |
| `--with-requirements` | 临时增加文件所列依赖 | 输入文件 | 默认无，requirements 文本、含内联依赖的 Python 文件或 `pylock.toml` |
| `--isolated` | 使用全新隔离环境 | 行为控制 | 关闭，传入启用 |
| `--no-sync` | 跳过环境同步，隐含 `--frozen` | 行为控制 | 关闭，传入启用 |
| `-s`、`--script` | 强制按 Python 脚本解释入口 | 行为控制 | 关闭，传入启用 |
| `--gui-script` | 按 Python GUI 脚本解释入口 | 行为控制 | 关闭，传入启用 |
| `--no-project` | 忽略项目环境 | 行为控制 | 关闭，传入启用 |

</details>

<a id="table-5"></a>

表 5 原始回合转换参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `source`（位置参数） | 指定原始录制 | 输入目录 | 必填，可传原始目录或包含 `raw/` 的推理会话目录 |
| `--output` | 指定 LeRobot 数据集目录 | 输出目录 | 默认在 `source` 同级创建 `lerobot_<输入目录名>`。输出须在原始目录外且尚不存在 |
| `--workers` | 设置并行转换的回合数 | 输入值 | 正整数。自动选择时取可用 CPU 数与 32 的较小值。实际并行数不超过保留回合数，内存不足时可调小 |
| `--eval-split` | 验证回合比例 | 输入值 | 范围 `[0, 1)`，默认 `0.1`。过滤后仅剩一个回合时默认 `0`，显式指定正比例会报错 |
| `--eval-split-strategy` | 选择验证回合 | 输入值 | 默认 `random` 随机划分，`tail` 留出末尾回合 |
| `--eval-split-seed` | 随机划分种子 | 输入值 | 默认 `1000` |
| `--action-source` | 选择七轴动作标签 | 输入值 | 默认 `future_state` 取下一帧实测关节角并保留回位段。`command` 取下一帧下发的关节指令，仅使用回位前的连续遥操帧 |
| `-h`、`--help` | 打印脚本帮助 | 标准输出 | 默认执行转换，传入后显示帮助并退出 |

- **筛选**  完整回合中，夹爪开度须至少一次从 `≥ 0.8` 降至 `< 0.8` 再恢复到 `≥ 0.8`。`command` 模式还要求至少两帧遥操指令。
- **对齐**  选中片段的 N 帧生成 N−1 条样本。观测取当前帧图像、实测关节角和夹爪开度。两种模式的第 8 维动作都取下一帧实测开度。
- **核对输出**  示例录制保留 52 个回合，共 23,371 条样本。原始右腕 JPEG 内嵌在 `data/` 的 Parquet 文件中。查看 `meta/handumi_convert.json` 核对动作来源、回合映射和跳过原因。[训练时](#sec-3-1)将 YAML 中的 `dataset.root` 设为输出目录。

<a id="sec-2-2"></a>

### 2.2 多次采集的数据合并

将每次采集分别按[第 2.1 节](#sec-2-1)转换，把要一起训练的 LeRobot 数据集放在同一个父目录下。完整任务、抓取段和放置段建议分别合并。下面以两次采集为例。

```text
data/handumi_data/collections/
├── lerobot_record_01/
│   ├── meta/
│   └── data/
└── lerobot_record_02/
    ├── meta/
    └── data/
```

[合并脚本](../../scripts/merge_umi_lerobot.py)按目录名排序，只读取直接子目录。多个路径指向同一数据集目录时会拒绝合并。输入须为 LeRobot v3.0 内嵌图像数据，每个回合对应一个 Parquet 行组。机器人类型、帧率、特征定义和动作来源须一致，不能混合 7 维与 8 维数据。若所有输入都没有动作来源记录，请先自行确认标签含义一致。

```bash
# 按第 3 节的默认划分合并，输出目录必须在输入目录外且尚不存在
uv run --no-sync python scripts/merge_umi_lerobot.py \
  data/handumi_data/collections \
  --output data/handumi_data/merged
```

<a id="table-6"></a>

表 6 多次采集的数据合并参数

| **参数** | **用途** | **默认值** |
| --- | --- | --- |
| `source`（位置参数） | 包含至少两份数据集的父目录 | 必填 |
| `--output` | 指定新数据集目录 | 在父目录同级创建 `merged_<父目录名>` |
| `--eval-split` | 每个任务留出的验证回合比例，取值范围为 `[0, 1)` | `0.1` |
| `--eval-split-strategy` | 取随机回合（`random`）或末尾回合（`tail`） | `random` |
| `--eval-split-seed` | 随机划分种子 | `1000` |

合并会保留原始 JPEG、关节状态、动作和所有 TCP 字段，重新编排回合号、全局帧号和任务号。输出可独立使用，请预留约等于输入总大小的磁盘空间。

核对终端显示的总回合数和总帧数是否等于各输入之和。`meta/handumi_merge.json` 记录每个来源对应的回合范围（含起点、不含终点）和训练、验证回合编号。`meta/stats.json` 中的 `observation.state` 和 `action` 只统计训练回合，其余统计量覆盖全部回合。

在[第 3.1 节](#sec-3-1)将 `dataset.root` 设为 `data/handumi_data/merged`，将 `dataset.repo_id` 设为 `handumi/merged`。**训练与合并时的划分参数须一致**。如果修改了上述三个划分参数，请同步修改训练配置中的 `dataset.eval_split`、`dataset.eval_split_strategy` 和 `dataset.eval_split_seed`。训练入口不会自动读取合并清单。

<a id="sec-3"></a>

## 3 训练

**新训和微调前核对验证划分。** 两份 YAML 均按任务随机留出 10% 的回合，种子为 `1000`。每个任务的验证回合数向上取整，划分后训练集须非空。[划分规则](../../src/lerobot/datasets/factory.py)

[训练入口](../../src/lerobot/scripts/lerobot_train.py)直接使用已有的归一化统计量。请对照 `meta/handumi_convert.json` 或 `meta/handumi_merge.json`，保持验证比例、策略和种子一致。若更改划分或旧报告缺少划分记录，请按新参数重新转换或合并到新目录。仅有一个回合时，将 `dataset.eval_split` 和 `eval_steps` 设为 `0`，将 `keep_best_and_last` 设为 `false`。

<a id="sec-3-1"></a>

### 3.1 从头多卡训练

打开[关节角训练 YAML](../../scripts/config/umi/act_handumi_joints_train.yaml)，核对数据集和 GPU 编号。使用[第 2 节](#sec-2)转换或合并的关节角数据集时，同步修改 `dataset.root` 和 `dataset.repo_id`。确保本地已缓存或能下载 [ResNet18 初始化权重](../../src/lerobot/policies/act/configuration_act.py)。

```bash
# 使用前一帧和当前帧训练双帧关节角 ACT
scripts/train_act_handumi_joints.sh \
  --config_path scripts/config/umi/act_handumi_joints_train.yaml
```

[启动器](../../scripts/launch_handumi_training.py)按 `gpu_ids` 为每张卡启动一个进程。双卡时确认终端显示两张可见 GPU，记下 `--output_dir`。对照输出目录的 `split_manifest.json` 和数据集的转换或合并清单，核对训练、验证回合编号。

<a id="table-7"></a>

表 7 新训与微调脚本参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--config_path` | 指定 YAML 配置 | 输入文件 | [新训脚本](../../scripts/train_act_handumi_joints.sh)默认读取 `act_handumi_joints_train.yaml`，[微调脚本](../../scripts/finetune_act_handumi_joints.sh)默认读取 `act_handumi_joints_finetune.yaml`。两者均在 `scripts/config/umi/` 下，支持空格或等号传值 |
| `-h`、`--help` | 显示帮助并退出 | 标准输出 | 默认关闭 |

<a id="table-8"></a>

表 8 新训与微调常用 YAML 配置

| **配置项** | **用途** | **输入/输出** | **示例设置** |
| --- | --- | --- | --- |
| `dataset.root` | 指定关节角数据集 | 输入目录 | `data/handumi_data/umi-joints-passed`，相对路径从仓库根目录解析 |
| `dataset.repo_id` | 标识数据集 | 输入值 | `local/umi-joints-passed`，换数据时与路径一起修改 |
| `gpu_ids` | 选择 GPU | 输入值 | 双卡 `[0, 1]`，单卡可改为 `[0]` |
| `batch_size` | 每卡每批样本数 | 输入值 | 每卡 10，双卡共 20 |
| `accelerator.mixed_precision` | 混合精度 | 输入值 | `bf16` |
| `steps` | 训练总步数 | 输入值 | 新训 30,000，微调 8,000 |
| `eval_steps` | 验证间隔 | 输入值 | 新训 2,000 步，微调 1,000 步 |
| `save_freq` | 定期保存间隔 | 输入值 | 新训 2,000 步，微调 1,000 步 |

<a id="sec-3-2"></a>

### 3.2 微调已有模型

打开[关节角微调 YAML](../../scripts/config/umi/act_handumi_joints_finetune.yaml)，将 `policy.path` 设为 `<原训练输出目录>/checkpoints/best/pretrained_model`。也可将 `best` 换成 `last` 或具体步数。保留模型目录中的 `config.json`、`model.safetensors` 和处理器文件。换数据时同步修改[表 8](#table-8)中的数据集路径和标识，并核对验证划分。

相机键、关节顺序、单位和维度须与检查点一致。**模型和数据集必须同为 7 维，或同为含右夹爪的 8 维。** 微调继承原模型的观测帧数和动作块长度，使用[当前数据的统计量](../../src/lerobot/scripts/lerobot_train.py)和新优化器，从第 0 步开始。策略和视觉骨干的学习率均为 `1e-6`。要恢复优化器和步数，请改用[续训](#sec-3-5)。

```bash
# 加载已有 ACT 权重进行双卡微调
scripts/finetune_act_handumi_joints.sh \
  --config_path scripts/config/umi/act_handumi_joints_finetune.yaml
```

<a id="sec-3-3"></a>

### 3.3 查看训练曲线

两份 YAML 默认启用 Trackio。在训练主机另开终端，进入同一仓库根目录，使用同一账户和缓存目录。[Trackio 日志](../../src/lerobot/common/trackio_utils.py)

```bash
# 在训练主机查看训练和验证曲线
uv run --no-sync trackio show \
  --project lerobot \
  --host 127.0.0.1
```

打开终端输出的网址。仅在可信局域网中远程访问时，将 `--host` 改为 `0.0.0.0`，并用训练主机的局域网 IP 和实际端口打开只读链接。请保管好含 `write_token` 的写入链接。

新训选择 `act_rm75b_joints-<短 ID>`，微调选择 `act_rm75b_joints_finetune-<短 ID>`。查看 `train/loss`、`train/l1_loss` 和 `train/kld_loss`。验证指标 `eval/eval_loss` 越低越好。

<details>
<summary>Trackio 仪表盘参数和环境变量</summary>

<a id="table-9"></a>

表 9 Trackio 仪表盘参数和环境变量

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `dashboard` | 选择仪表盘 | 输入值 | 默认项目仪表盘，位置参数 `registry` 打开注册表，此时省略 `--project` |
| `--project` | 选择项目 | 输入值 | 默认显示项目列表，接受项目名 |
| `--host` | 选择监听地址 | 输入值 | 默认取 `GRADIO_SERVER_NAME`，可传本机 IP 或 `0.0.0.0`（所有 IPv4 网卡） |
| `--theme` | 兼容旧主题参数 | 输入值 | 默认 `default`，此版本忽略主题字符串 |
| `--mcp-server` | 启用 MCP 接口 | 行为控制 | 默认关闭，传入启用，需 `trackio[mcp]` |
| `--footer` | 显示页脚 | 行为控制 | 默认开启，传入保持开启 |
| `--no-footer` | 隐藏写入链接中的页脚 | 行为控制 | 关闭，传入启用 |
| `--color-palette` | 设置曲线配色 | 输入值 | 默认取 `TRACKIO_COLOR_PALETTE` 或内置配色，接受逗号分隔的十六进制颜色 |
| `--frontend` | 指定自定义前端 | 输入目录 | 默认依次查找 `TRACKIO_FRONTEND_DIR`、Trackio 配置和内置前端，目录须含 `index.html` |
| `GRADIO_SERVER_NAME` | 默认监听地址 | 环境变量 | 默认 `127.0.0.1`，主机名或 IP |
| `GRADIO_SERVER_PORT` | 查找空闲端口的起点 | 环境变量 | 默认 `7860`，TCP 端口号 |
| `TRACKIO_DIR` | 本地数据库目录 | 环境变量，输入兼输出目录 | 默认 `$HF_HOME/trackio`，指定后优先使用该目录 |
| `HF_HOME` | Hugging Face 缓存根目录 | 环境变量，输入兼输出目录 | 默认在用户缓存目录下，通常为 `$HOME/.cache/huggingface`，接受目录路径 |
| `-h`、`--help` | 打印帮助 | 标准输出 | 默认关闭，传入显示 |

</details>

<a id="sec-3-4"></a>

### 3.4 查看训练结果及检查点

以终端显示的 `--output_dir` 为准。新训默认写入 `outputs/train/act_rm75b_joints_<时间戳>`，微调默认写入 `outputs/train/act_rm75b_joints_finetune_<时间戳>`。

默认配置启用 `keep_best_and_last`。[保存检查点](../../src/lerobot/common/train_utils.py)时保留验证损失最低的 `checkpoints/best` 和最近保存的 `checkpoints/last`。首次成功验证后才会出现 `best`。两者可能指向同一步，请保留完整的 `checkpoints/` 目录。

<a id="sec-3-5"></a>

### 3.5 恢复中断的训练

保留原运行目录下完整的 `checkpoints/`，包括 `last` 对应的 `training_state/`、`pretrained_model/` 和[验证协议](../../src/lerobot/scripts/lerobot_train.py#L716)。将下方示例路径替换为中断任务的原输出目录，在仓库根目录运行[关节角续训脚本](../../scripts/resume_act_handumi_joints.sh)。

```bash
# 从原运行目录的最近检查点恢复双卡训练
scripts/resume_act_handumi_joints.sh \
  "outputs/train/<运行目录名>"
```

脚本使用 GPU 0 和 1 [恢复优化器和步数](../../src/lerobot/common/train_utils.py)。训练总步数和输出目录沿用检查点配置，终端输出同时追加到 `<原运行目录>.log`。

<a id="table-10"></a>

表 10 关节角续训脚本参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 原运行目录（位置参数） | 自动定位最近检查点 | 输入目录 | 与 `--config_path` 二选一 |
| `--config_path` | 显式指定原训练配置 | 输入文件 | `<原运行目录>/checkpoints/last/pretrained_model/train_config.json` |
| `-h`、`--help` | 显示帮助并退出 | 标准输出 | 默认关闭 |

<a id="sec-4"></a>

## 4 离线评估

<a id="sec-4-1"></a>

### 4.1 运行离线评估

- **检查点**  保留模型权重、配置、处理器文件和 `train_config.json`。`split_manifest.json` 可放在模型目录或其上一级。训练配置与划分清单记录的数据集 ID 和本地路径须一致。[检查点解析](../../src/lerobot/utils/umi_evaluation.py#L39) · [模型加载](../../src/lerobot/export/package.py#L52)
- **原数据**  保持原目录可读。`meta/` 下应有 `info.json`、`stats.json`、`tasks.parquet` 和 `episodes/` 下的 Parquet 文件。评估只取无需补帧的完整窗口。每个留出回合至少需要 `n_obs_steps + chunk_size + windows_per_episode - 2` 帧。[元数据与窗口检查](../../src/lerobot/utils/umi_evaluation.py#L97)
- **帧数**  双帧观测、50 步动作块、每回合 8 个窗口时，至少要 **58 帧**。回合较短时可减小 `--windows-per-episode`，即使只取 1 个窗口也需要 51 帧。

运行[离线评估脚本](../../scripts/eval_act_handumi_joints.sh)前，将 `<训练输出目录>` 替换为[第 3.4 节](#sec-3-4)的新训或微调输出目录。要评估最低验证损失的模型，把 `last` 改为 `best`。

```bash
# 在已保存的留出回合上评估最新检查点
scripts/eval_act_handumi_joints.sh \
  --checkpoint "<训练输出目录>/checkpoints/last" \
  --device cuda:0
```

<a id="table-11"></a>

表 11 关节角离线评估参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `HF_HUB_OFFLINE` | 禁止 Hugging Face Hub 请求 | 环境变量 | 启动脚本自动设为 `1`，仅约束 Hub |
| `--checkpoint` | 指定检查点 | 输入目录 | 必填，`last`、`best`、具体步数目录或模型子目录，传步数目录时按 `eval_use_ema` 选权重 |
| `--device` | 指定推理设备 | 输入值 | 默认 `cuda:0`，可传 `cpu` 或可见的 CUDA 设备名 |
| `--windows-per-episode` | 每个留出回合等间隔抽取的窗口数 | 输入值 | 默认 `8`，正整数，不超过最短回合可用的完整窗口数 |
| `--batch-size` | 每批推理的窗口数 | 输入值 | 默认 `1`，正整数 |
| `-h`、`--help` | 打印脚本帮助 | 标准输出 | 默认关闭，传入显示 |

<a id="sec-4-2"></a>

### 4.2 查看评估结果

终端显示留出回合数、窗口总数和各关节的平均绝对误差（MAE）、绝对误差第 95 百分位（P95），单位为度。新训示例分别统计执行窗口（前 10 步）和完整动作块（50 步）。8 维模型还显示右夹爪归一化开度的 MAE。

<a id="sec-5"></a>

## 5 部署双帧模型时的输入要求

新训示例用同一回合的前一帧和当前帧，回合开头用首帧补齐。30 Hz 下两帧相隔约 33 毫秒，从当前帧对应的动作开始预测 50 步（约 1.67 秒），执行前 10 步（约 0.33 秒）。单帧检查点沿用原配置，双帧模型需训练新增的时间编码。

- 每回合开始调用 `policy.reset()`。逐帧调用 `select_action` 时，即使仍在执行队列中的动作，策略也会更新观测历史。
- 给 `predict_action_chunk` 传单帧时，每调用一次才推进一帧。若只在重规划时调用，在采集端缓存连续观测，按从旧到新的顺序传入完整窗口。
- 显式窗口不读写策略缓存。双帧 ONNX 模型也需要完整窗口。状态形状为 `[B, 2, 7]`，含右夹爪时为 `[B, 2, 8]`，每路图像为 `[B, 2, 3, H, W]`。

[ACT 观测缓存](../../src/lerobot/policies/act/modeling_act.py#L97) · [导出输入形状](../../src/lerobot/export/exporter.py#L104)

<a id="appendix"></a>

## 附录

<a id="table-index"></a>

### 表格名录

- [表 1 uv sync 与 uv run 常用参数](#table-1)
- [表 2 uv sync 专用参数](#table-2)
- [表 3 uv sync 与 uv run 通用参数（续表 1）](#table-3)
- [表 4 uv run 专用参数（通用选项见表 1、表 3）](#table-4)
- [表 5 原始回合转换参数](#table-5)
- [表 6 多次采集的数据合并参数](#table-6)
- [表 7 新训与微调脚本参数](#table-7)
- [表 8 新训与微调常用 YAML 配置](#table-8)
- [表 9 Trackio 仪表盘参数和环境变量](#table-9)
- [表 10 关节角续训脚本参数](#table-10)
- [表 11 关节角离线评估参数](#table-11)
