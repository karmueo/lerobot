# UMI ACT 关节角训练与离线评估

## 目录

- [1 安装训练依赖](#sec-1)
- [2 数据转换](#sec-2)
  - [2.1 原始采集数据转换](#sec-2-1)
  - [2.2 多次采集的数据合并](#sec-2-2)
- [3 从头训练](#sec-3)
  - [3.1 设置数据和输出路径](#sec-3-1)
  - [3.2 启动双卡训练](#sec-3-2)
- [4 使用已有检查点](#sec-4)
  - [4.1 微调已有模型](#sec-4-1)
  - [4.2 恢复中断的训练](#sec-4-2)
- [5 查看训练曲线](#sec-5)
- [6 离线评估](#sec-6)
- [7 部署双帧模型时的输入要求](#sec-7)
- [附录](#appendix)
  - [表格名录](#table-index)

在仓库根目录用 Bash 操作。安装依赖后，按手头的数据和模型选择起点。训练会保存检查点，离线评估会报告各关节的预测误差。

- **只有原始录制**  先[转换数据](#sec-2)，再[从头训练](#sec-3)。
- **已有 LeRobot 数据集**  多次采集可先[合并数据](#sec-2-2)，单份数据可直接[从头训练](#sec-3)。有检查点时，可选择[微调](#sec-4-1)、[续训](#sec-4-2)或用原数据[离线评估](#sec-6)。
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
- **核对输出**  示例录制保留 52 个回合，共 23,371 条样本。原始右腕 JPEG 内嵌在 `data/` 的 Parquet 文件中。查看 `meta/handumi_convert.json` 核对动作来源、回合映射和跳过原因。[训练时](#sec-3-1)将 `act_data` 设为输出目录。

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

<a id="table-5a"></a>

表 5a 多次采集的数据合并参数

| 参数 | 用途 | 默认值 |
| --- | --- | --- |
| `source`（位置参数） | 包含至少两份数据集的父目录 | 必填 |
| `--output` | 指定新数据集目录 | 在父目录同级创建 `merged_<父目录名>` |
| `--eval-split` | 每个任务留出的验证回合比例，取值范围为 `[0, 1)` | `0.1` |
| `--eval-split-strategy` | 取随机回合（`random`）或末尾回合（`tail`） | `random` |
| `--eval-split-seed` | 随机划分种子 | `1000` |

合并会保留原始 JPEG、关节状态、动作和所有 TCP 字段，重新编排回合号、全局帧号和任务号。输出可独立使用，请预留约等于输入总大小的磁盘空间。

核对终端显示的总回合数和总帧数是否等于各输入之和。`meta/handumi_merge.json` 记录每个来源对应的回合范围（含起点、不含终点）和训练、验证回合编号。`meta/stats.json` 中的 `observation.state` 和 `action` 只统计训练回合，其余统计量覆盖全部回合。

在[第 3.1 节](#sec-3-1)将 `act_data` 设为 `data/handumi_data/merged`。**训练与合并时的划分参数须一致**。如果修改了上述三个划分参数，请同步修改训练命令中的 `--dataset.eval_split`、`--dataset.eval_split_strategy` 和 `--dataset.eval_split_seed`。训练入口不会自动读取合并清单。

<a id="sec-3"></a>

## 3 从头训练

确保本地已缓存或能下载 [ResNet18 初始化权重](../../src/lerobot/policies/act/configuration_act.py#L99)。

**新训和微调前检查统计量。** 示例按任务随机留出 10% 的回合，每个任务向上取整，种子为 `1000`。划分后训练集须非空。[划分规则](../../src/lerobot/datasets/factory.py#L243)

单份转换和合并均只用训练回合计算 `observation.state` 和 `action` 的归一化统计量，图像统计仍覆盖全部回合。单份数据查 `meta/handumi_convert.json`，合并数据查 `meta/handumi_merge.json`。`train_episodes` 和 `eval_episodes` 使用输出数据集的连续编号。合并时按合并后的回合重新划分。

[训练入口](../../src/lerobot/scripts/lerobot_train.py#L804)直接使用已有统计量。请保持训练与转换或合并时的验证比例、策略和种子一致。若更改划分或旧版转换报告缺少划分记录，请按新参数重新转换或合并到新目录。仅有一个回合时无法进行留出验证。沿用下方训练示例时，需同时设置 `--dataset.eval_split=0`、`--eval_steps=0` 和 `--keep_best_and_last=false`。

<a id="sec-3-1"></a>

### 3.1 设置数据和输出路径

在同一终端完成本节。将 `act_data` 改为数据集目录，每次新训都重新生成 `act_run`。目录已存在时[训练会退出](../../src/lerobot/configs/train.py#L370)。

```bash
# 填入训练数据目录
act_data="/path/to/prepared/umi-joints-passed"

# 用本地时间生成本次运行目录名
act_run="outputs/train/act_rm75b_joints_$(
  # 将时间格式化到纳秒
  date \
    +%Y%m%d_%H%M%S_%N
)"
```

<a id="table-6"></a>

表 6 Bash 路径变量

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `act_data` | 指定本地数据 | 输入目录 | 必填，数据根目录路径 |
| `act_run` | 指定本次运行 | 输出目录 | 无内置默认值，示例自动拼接目录前缀和时间戳 |

<details>
<summary>GNU date 参数</summary>

<a id="table-7"></a>

表 7 GNU date 参数（本机 date 手册）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `+FORMAT` | 格式化日期和时间 | 输入值 | 默认按语言环境显示，示例 `+%Y%m%d_%H%M%S_%N` |
| `-d`、`--date` | 解析指定时间 | 输入值 | 默认当前时间，日期时间字符串 |
| `--debug` | 解释日期解析过程 | 标准错误 | 默认关闭，传入显示 |
| `-f`、`--file` | 逐行解析时间 | 输入文件 | 默认不读文件，路径或 `-` 表示标准输入 |
| `-I`、`--iso-8601` | 输出 ISO 8601 | 输出格式 | 默认关闭，启用默认 `date`，可选 `hours`、`minutes`、`seconds`、`ns` |
| `--resolution` | 显示时钟分辨率 | 标准输出 | 默认关闭，传入显示 |
| `-R`、`--rfc-email` | 使用邮件日期格式 | 行为控制 | 关闭，传入启用 |
| `--rfc-3339` | 输出 RFC 3339 | 输出格式 | 默认关闭，传入 `date`、`seconds` 或 `ns` |
| `-r`、`--reference` | 读取文件修改时间 | 输入文件 | 默认当前时间，文件路径 |
| `-s`、`--set` | 设置系统时间，需相应权限 | 输入值 | 默认不修改，日期时间字符串 |
| `MMDDhhmm[[CC]YY][.ss]` | 按数字设置系统时间，需相应权限 | 输入值 | 默认不修改，月日时分及可选年份和秒 |
| `-u`、`--utc`、`--universal` | 使用协调世界时 | 行为控制 | 默认本地时间，传入切换 |
| `--help` | 打印帮助 | 标准输出 | 默认关闭，传入显示 |
| `--version` | 打印版本 | 标准输出 | 默认关闭，传入显示 |

</details>

```bash
# 让训练失败反映在日志管道的退出状态中
set \
  -o pipefail
```

<details>
<summary>Bash set 参数</summary>

<a id="table-8"></a>

表 8 Bash set 参数（本机 Bash 内置帮助）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-o`、`+o` | 启用或关闭命名选项 | 行为控制 | 继承终端设置，`pipefail` 初始关闭，开启后取最右侧失败命令的退出码，全部成功时为 0 |
| `-a`、`-o allexport` | 自动导出变量 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-b`、`-o notify` | 立即报告后台任务结束 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-e`、`-o errexit` | 遇未处理的失败时退出 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-f`、`-o noglob` | 禁用文件名展开 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-h`、`-o hashall` | 缓存命令位置 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-k`、`-o keyword` | 将命令后的赋值也加入环境 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-m`、`-o monitor` | 启用作业控制 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-n`、`-o noexec` | 只解析命令 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-p`、`-o privileged` | 启用特权模式 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-t`、`-o onecmd` | 执行一条命令后退出 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-u`、`-o nounset` | 引用未设置变量时报错 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-v`、`-o verbose` | 打印读取的命令 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-x`、`-o xtrace` | 跟踪执行过程 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-B`、`-o braceexpand` | 启用花括号展开 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-C`、`-o noclobber` | 防止重定向覆盖文件 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-E`、`-o errtrace` | 继承 ERR 陷阱 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-H`、`-o histexpand` | 启用历史展开 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-P`、`-o physical` | 按物理路径切换目录 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-T`、`-o functrace` | 继承 DEBUG 和 RETURN 陷阱 | 行为控制 | 继承当前设置，`-` 开启，`+` 关闭 |
| `-o emacs` | 使用 Emacs 编辑键位 | 行为控制 | 继承当前设置，`+o` 关闭 |
| `-o vi` | 使用 vi 编辑键位 | 行为控制 | 继承当前设置，`+o` 关闭 |
| `-o history` | 记录命令历史 | 行为控制 | 继承当前设置，`+o` 关闭 |
| `-o ignoreeof` | 忽略交互式输入结束符 | 行为控制 | 继承当前设置，`+o` 关闭 |
| `-o interactive-comments` | 解析交互式注释 | 行为控制 | 继承当前设置，`+o` 关闭 |
| `-o nolog` | 保留的兼容选项 | 行为控制 | 当前无效果 |
| `-o posix` | 启用 POSIX 行为 | 行为控制 | 继承当前设置，`+o` 关闭 |
| `--` | 结束选项解析 | 行为控制 | 默认不传，单独使用清空位置参数 |
| `-` | 停止选项解析并关闭跟踪和回显 | 行为控制 | 默认不传，后接可选参数 |
| `arg ...` | 替换位置参数 | 输入值 | 默认保留，接受字符串序列 |

</details>

```bash
# 只创建父目录，运行目录由训练脚本创建
mkdir \
  -p \
  outputs/train
```

<details>
<summary>GNU mkdir 参数</summary>

<a id="table-9"></a>

表 9 GNU mkdir 参数（本机 mkdir 手册）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `DIRECTORY ...` | 指定要创建的目录 | 输出目录 | 必填，一个或多个路径 |
| `-p`、`--parents` | 补齐父目录并允许目录已存在 | 行为控制 | 关闭，传入启用 |
| `-m`、`--mode` | 设置目录权限 | 输入值 | 默认受 umask 限制，接受八进制或符号模式 |
| `-v`、`--verbose` | 显示新建目录 | 标准输出 | 默认关闭，传入显示 |
| `-Z` | 使用默认 SELinux 上下文 | 行为控制 | 默认遵循系统设置，传入启用 |
| `--context` | 指定 SELinux 或 SMACK 上下文 | 输入值 | 默认遵循系统设置，裸选项同 `-Z`，可传上下文字符串 |
| `--help` | 打印帮助 | 标准输出 | 默认关闭，传入显示 |
| `--version` | 打印版本 | 标准输出 | 默认关闭，传入显示 |

</details>

<a id="sec-3-2"></a>

### 3.2 启动双卡训练

示例共训练 30,000 步，每卡每批 10 个样本，每次更新共 20 个样本，每 2,000 步验证并保存一次。`uv run` 的参数见[表 4](#table-4)。训练期间可另开终端[查看曲线](#sec-5)。

**检查点清理**  启用 `--keep_best_and_last=true` 后，每次保存会[清理](../../src/lerobot/common/train_utils.py#L240)未被 `best` 或 `last` 引用的受管检查点。启用前的旧检查点需另行处理。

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

- **完成标志**  [训练日志](../../src/lerobot/scripts/lerobot_train.py#L1236) `$act_run.log` 显示 `End of training`。
- **检查点**  `$act_run/checkpoints/last` 指向最近保存的检查点，`best` 指向留出集损失最低的检查点。两者可指向同一步。

<details>
<summary>torchrun 启动参数</summary>

<a id="table-10"></a>

表 10 torchrun 启动参数（[PyTorch 2.15.0](../../uv.lock#L7370) 的 `torch.distributed.run`）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | 限制 GPU 可见性及顺序 | 环境变量 | 默认继承环境，示例 `0,1`，设备编号以逗号分隔 |
| `training_script` | 指定训练入口 | 输入值 | 必填，脚本路径或使用 `-m` 时的模块名 |
| `training_script_args ...` | 传给训练入口 | 输入值 | 默认无，训练参数见后表 |
| `--standalone` | 单机自动选择 c10d、空闲端口和会合 ID，覆盖手动设置 | 行为控制 | 关闭，传入启用 |
| `--nnodes` | 节点数 | 输入值 | 默认 `1:1`，正整数或 `最小值:最大值` |
| `--nproc-per-node`、`--nproc_per_node` | 每节点进程数 | 输入值 | 默认 `1`，正整数或 `auto`、`gpu`、`cpu`、`xpu` |
| `--rdzv-backend`、`--rdzv_backend` | 会合后端 | 输入值 | 默认 `static`，已注册的后端名 |
| `--rdzv-endpoint`、`--rdzv_endpoint` | 会合地址 | 输入值 | 默认空，`主机:端口` |
| `--rdzv-id`、`--rdzv_id` | 会合组标识 | 输入值 | 默认字符串 `none`，接受字符串 |
| `--rdzv-conf`、`--rdzv_conf` | 会合配置 | 输入值 | 默认空，逗号分隔的 `键=值` |
| `--max-restarts`、`--max_restarts` | 最大重启次数 | 输入值 | 默认 `0`，非负整数 |
| `--monitor-interval`、`--monitor_interval` | 进程检查间隔 | 输入值 | 默认 `0.1` 秒，正数 |
| `--start-method`、`--start_method` | 进程启动方式 | 输入值 | 默认 `spawn`，可选 `fork`、`forkserver` |
| `--event-log-handler`、`--event_log_handler` | 事件处理器 | 输入值 | 默认 `null`，已注册的名称 |
| `--role` | 进程角色 | 输入值 | 默认 `default`，字符串 |
| `-m`、`--module` | 将入口解释为 Python 模块 | 行为控制 | 关闭，传入启用 |
| `--no-python`、`--no_python` | 直接执行入口，跳过 Python | 行为控制 | 关闭，传入启用 |
| `--run-path`、`--run_path` | 在解释器中按绝对路径运行脚本，优先于 `--no-python` | 行为控制 | 关闭，传入启用 |
| `--log-dir`、`--log_dir` | 保存各进程日志 | 输出目录 | 默认自动选择临时目录，接受目录路径 |
| `-r`、`--redirects` | 按进程重定向流 | 输出流 | 默认 `0`，`1` 标准输出、`2` 标准错误、`3` 两者，或 `0:1,1:2` 等映射 |
| `-t`、`--tee` | 重定向并显示到终端 | 输出流 | 默认 `0`，格式同 `--redirects` |
| `--log-line-prefix-template`、`--log_line_prefix_template` | 设置进程日志前缀 | 输入值 | 默认 `[角色本地序号]:`，可用 `role_name`、`local_rank`、`rank`、`hostname` 模板变量 |
| `--local-ranks-filter`、`--local_ranks_filter` | 限制终端显示的本地进程 | 输入值 | 默认全部，逗号分隔的编号 |
| `--duplicate-stdout-filters`、`--duplicate_stdout_filters` | 另存匹配的标准输出行 | 输入值 | 默认无，逗号分隔的字符串，双逗号转义 |
| `--duplicate-stderr-filters`、`--duplicate_stderr_filters` | 另存匹配的标准错误行 | 输入值 | 默认无，格式同上一项 |
| `--node-rank`、`--node_rank` | 静态会合的节点序号 | 输入值 | 默认 `0`，非负整数 |
| `--master-addr`、`--master_addr` | 静态会合的主机 | 输入值 | 默认 `127.0.0.1`，主机名或 IP |
| `--master-port`、`--master_port` | 静态会合端口 | 输入值 | 静态模式默认 `29500`，本例自动选空闲端口，接受 TCP 端口号 |
| `--local-addr`、`--local_addr` | 本机地址 | 输入值 | 默认自动查找，主机名或 IP |
| `--logs-specs`、`--logs_specs` | 日志实现 | 输入值 | 默认内置，`torchrun.logs_specs` 入口名 |
| `--numa-binding`、`--numa_binding` | 绑定 CPU | 输入值 | 默认不绑定，可选 `node`、`socket`、`exclusive`、`core-complex` |
| `--signals-to-handle`、`--signals_to_handle` | 转发信号 | 输入值 | 默认 `SIGTERM,SIGINT,SIGHUP,SIGQUIT`，逗号分隔的信号名 |
| `--shutdown-timeout`、`--shutdown_timeout` | 正常退出等待时间 | 输入值 | 默认取 `TORCH_ELASTIC_SHUTDOWN_TIMEOUT` 或 30 秒，整数秒 |
| `--virtual-local-rank`、`--virtual_local_rank` | 让每个进程以本地序号 0 访问分配的 GPU | 行为控制 | 关闭，传入启用 |
| `--print-completion`、`--print_completion` | 打印补全脚本 | 标准输出 | 默认不打印，需 shtab，支持 `bash`、`zsh`、`tcsh` |
| `-h`、`--help` | 打印帮助 | 标准输出 | 默认关闭，传入显示 |

</details>

<details>
<summary>数据划分、视频解码和图像增强参数</summary>

<a id="table-11"></a>

表 11 lerobot_train [数据集参数](../../src/lerobot/configs/default.py#L31)（[加载逻辑](../../src/lerobot/datasets/factory.py)）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--dataset.root` | 本地数据根目录 | 输入目录 | 默认按 ID 查找，本流程须传实际路径 |
| `--dataset.repo_id` | 标识数据集 | 输入值 | 必填，`命名空间/名称` |
| `--dataset.repo_type` | 选择仓库类型 | 输入值 | 默认 `dataset`，另有 `bucket`，本例用本地数据 |
| `--dataset.episodes` | 限定可用回合 | 输入值 | 默认全部，非负整数列表，不可重复 |
| `--dataset.exclude_episodes` | 从可用回合中剔除 | 输入值 | 默认不剔除，回合编号列表 |
| `--dataset.revision` | 选择数据版本 | 输入值 | 默认未指定，版本字符串 |
| `--dataset.video_backend` | 选择[解码器](../../src/lerobot/datasets/video_utils.py) | 输入值 | [默认](../../src/lerobot/utils/import_utils.py#L91)优先 `torchcodec`，不可用时用 `pyav`，旧名 `video_reader` 等同 `pyav` |
| `--dataset.video_decoder_cache_size` | 限制解码器缓存 | 输入值 | 默认由后端决定，正整数 |
| `--dataset.return_uint8` | 按 8 位无符号整数读取 RGB | 行为控制 | 配置默认 `false`，本训练入口固定为 `true` |
| `--dataset.depth_output_unit` | 深度图单位 | 输入值 | 默认 `mm`，另可选 `m`，无深度图时无效 |
| `--dataset.use_imagenet_stats` | 采用 ImageNet 图像统计量 | 行为控制 | 默认 `true`，布尔值 |
| `--dataset.eval_split` | 每个任务留出的回合比例 | 输入值 | 默认 `0.0`，范围 `[0, 1)`，示例 `0.1` |
| `--dataset.eval_split_strategy` | 选择留出方式 | 输入值 | 默认 `tail`（末尾），可选 `random`（随机） |
| `--dataset.eval_split_seed` | 固定随机划分 | 输入值 | 默认 `1000`，整数 |
| `--dataset.streaming` | 启用流式读取 | 行为控制 | 默认 `false`，布尔值，留出验证要求关闭 |
| `--dataset.storage_options` | 存储后端选项 | 输入值 | 默认未设置，字符串字典，不含 `revision` 或密钥 |
| `--dataset.image_transforms.enable` | 启用[图像增强](../../src/lerobot/transforms/transforms.py#L1444) | 行为控制 | 默认 `false`，布尔值 |
| `--dataset.image_transforms.backend` | 执行增强的位置 | 输入值 | 默认 `dataloader`，可选 `gpu` |
| `--dataset.image_transforms.gpu_compile` | 编译 GPU 增强 | 行为控制 | 默认 `true`，布尔值 |
| `--dataset.image_transforms.gpu_chunk_size` | GPU 每次处理的样本数 | 输入值 | 默认 `32`，正整数或 `null`（整批） |
| `--dataset.image_transforms.max_num_transforms` | 每帧最多使用的变换数 | 输入值 | 默认 `3`，从 1 到可用变换总数 |
| `--dataset.image_transforms.random_order` | 随机排列变换 | 行为控制 | 默认 `false`，布尔值 |
| `--dataset.image_transforms.tfs` | 配置变换及权重 | 输入值 | 默认亮度、对比度、饱和度、色调、锐度和仿射变换，按名称映射到 `type`、`weight` 和 `kwargs` |

</details>

<details>
<summary>ACT 观测、动作、网络和优化器参数</summary>

<a id="table-12"></a>

表 12 lerobot_train [ACT 参数](../../src/lerobot/policies/act/configuration_act.py)和[策略通用参数](../../src/lerobot/configs/policies.py)

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--policy.type` | 按策略类型新训 | 输入值 | 无默认值，本流程选 `act`，与 `--policy.path` 互斥 |
| `--policy.path` | 载入策略配置、权重和处理器 | 输入目录或值 | 默认未设置，微调传模型目录或 Hub ID |
| `--policy.device` | 指定设备 | 输入值 | 默认自动选择，支持 `cuda`、`cuda:N`、`cpu`、`mps` 等可用设备 |
| `--policy.dtype` | 参数存储类型 | 输入值 | 默认 `null`（PyTorch 默认值），接受支持的浮点类型 |
| `--policy.use_amp` | 策略的自动混合精度开关 | 行为控制 | 默认 `false`，布尔值，训练精度见 `--accelerator.mixed_precision` |
| `--policy.n_obs_steps` | 含当前帧的连续观测数 | 输入值 | 默认 `1`，正整数，本例 `2` |
| `--policy.chunk_size` | 每次预测的动作步数 | 输入值 | 默认 `100`，正整数，本例 `50` |
| `--policy.n_action_steps` | 每次执行的前缀步数 | 输入值 | 默认 `100`，正整数且不超过 `chunk_size`，本例 `10` |
| `--policy.temporal_ensemble_coeff` | 设置动作时间集成系数 | 输入值 | 默认 `null`（禁用），设为浮点数时执行步数须为 `1` |
| `--policy.input_features` | 描述输入名称、类型和形状 | 输入值 | 默认空字典，新训从数据推导，接受[特征映射](../../src/lerobot/configs/types.py) |
| `--policy.output_features` | 描述动作类型和形状 | 输入值 | 默认空字典，新训从数据推导，接受特征映射 |
| `--policy.normalization_mapping` | 按特征类型设置归一化 | 输入值 | 默认视觉、状态和动作均为 `MEAN_STD`，支持[归一化模式映射](../../src/lerobot/configs/types.py#L34) |
| `--policy.vision_backbone` | 指定视觉骨干 | 输入值 | 默认 `resnet18`，兼容的 torchvision ResNet 名称 |
| `--policy.pretrained_backbone_weights` | 初始化视觉骨干 | 输入值 | 默认 `ResNet18_Weights.IMAGENET1K_V1`，传匹配的权重名或 `null` 跳过 |
| `--policy.replace_final_stride_with_dilation` | 用空洞卷积替代末层降采样 | 行为控制 | 默认关闭，启用需骨干支持 |
| `--policy.pre_norm` | 在 Transformer 子层前归一化 | 行为控制 | 默认 `false`，布尔值 |
| `--policy.dim_model` | 隐藏维度 | 输入值 | 默认 `512`，正整数，须能被注意力头数整除 |
| `--policy.n_heads` | 注意力头数 | 输入值 | 默认 `8`，正整数 |
| `--policy.dim_feedforward` | 前馈层维度 | 输入值 | 默认 `3200`，正整数 |
| `--policy.feedforward_activation` | 前馈层[激活函数](../../src/lerobot/policies/act/modeling_act.py#L797) | 输入值 | 默认 `relu`，函数还识别 `gelu`、`glu` |
| `--policy.n_encoder_layers` | 编码器层数 | 输入值 | 默认 `4`，正整数 |
| `--policy.n_decoder_layers` | 解码器层数 | 输入值 | 默认 `1`，正整数 |
| `--policy.use_vae` | 启用变分自编码器 | 行为控制 | 默认 `true`，布尔值 |
| `--policy.latent_dim` | 潜变量维度 | 输入值 | 默认 `32`，正整数 |
| `--policy.n_vae_encoder_layers` | 变分编码器层数 | 输入值 | 默认 `4`，正整数 |
| `--policy.dropout` | Transformer 丢弃概率 | 输入值 | 默认 `0.1`，范围 `[0, 1]` |
| `--policy.kl_weight` | KL 散度损失权重 | 输入值 | 默认 `10`，浮点数 |
| `--policy.optimizer_lr` | 主网络 AdamW 学习率 | 输入值 | 默认 `1e-5`，非负浮点数 |
| `--policy.optimizer_lr_backbone` | 视觉骨干学习率 | 输入值 | 默认 `1e-5`，非负浮点数 |
| `--policy.optimizer_weight_decay` | AdamW 权重衰减 | 输入值 | 默认 `1e-4`，非负浮点数 |
| `--policy.optimizer_fused` | 融合 AdamW 运算 | 行为控制 | 默认 `null`，可显式传布尔值 |
| `--policy.pretrained_path` | 记录预训练权重来源 | 输入目录 | 默认未设置，路径，微调用 `--policy.path` 加载配置 |
| `--policy.pretrained_revision` | 固定预训练模型版本 | 输入值 | 默认未指定，分支、标签或提交哈希 |
| `--policy.use_peft` | 使用参数高效微调 | 行为控制 | 默认 `false`，布尔值，启用需已有模型和 PEFT 依赖 |
| `--policy.push_to_hub` | 训练结束后上传模型 | 行为控制 | 默认 `true`，布尔值，示例关闭 |
| `--policy.repo_id` | 指定上传目标 | 输出仓库 | 默认未设置，本地启用上传时必填 `命名空间/名称` |
| `--policy.private` | 设置仓库可见性 | 行为控制 | 默认 `null`，布尔值 |
| `--policy.tags` | 设置模型标签 | 输入值 | 默认未设置，字符串列表 |
| `--policy.license` | 指定模型许可 | 输入值 | 默认未设置，字符串 |
| `--policy.trust_remote_code` | 允许加载远程代码 | 行为控制 | 默认 `false`，布尔值 |

</details>

<details>
<summary>训练步数、检查点、验证和 Trackio 记录参数</summary>

以下参数适用于本地 ACT 训练。使用默认预设时，优化器由 [ACT 配置](../../src/lerobot/policies/act/configuration_act.py)生成，学习率和权重衰减用[表 12](#table-12)中的策略参数设置。

<a id="table-13"></a>

表 13 lerobot_train [训练与保存参数](../../src/lerobot/configs/train.py)（[命令行解析](../../src/lerobot/configs/parser.py)）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--config_path` | 读取训练配置 | 输入文件、目录或值 | 默认未设置，支持本地配置文件、模型目录或 Hub ID |
| `--resume` | 恢复训练状态 | 行为控制 | 默认 `false`，布尔值，续训需 `--config_path` |
| `--output_dir` | 保存训练配置、划分和检查点 | 输出目录 | 默认 `outputs/train/日期/时间_任务名`，新运行传尚不存在的路径 |
| `--job_name` | 指定任务名 | 输入值 | 默认取策略名，有环境时加环境名前缀，字符串 |
| `--job.target` | 选择执行位置 | 输入值 | 默认未设置或 `local`，其他 HF Jobs 机型会提交远程任务 |
| `--gpu_ids` | 供 HandUMI 启动器选择设备 | 输入值 | 默认未设置，整数列表，本入口的进程数由 torchrun 控制 |
| `--seed` | 固定训练随机过程 | 输入值 | 默认 `1000`，整数或 `null` |
| `--cudnn_deterministic` | 使用确定性 cuDNN 算法 | 行为控制 | 默认 `false`，布尔值 |
| `--tf32` | 允许 TF32 运算 | 行为控制 | 默认 `true`，布尔值或 `null` |
| `--batch_size` | 每个训练进程的批大小 | 输入值 | 默认 `8`，正整数，本例 `10` |
| `--num_workers` | 每个训练进程的数据加载进程数 | 输入值 | 默认 `4`，非负整数，`0` 表示进程内加载，两例均为 `8` |
| `--prefetch_factor` | 各加载进程预取的批数 | 输入值 | 默认 `4`，正整数，工作进程数为 0 时忽略 |
| `--persistent_workers` | 跨轮次复用加载进程 | 行为控制 | 默认 `true`，布尔值，无加载进程时关闭 |
| `--dataloader_multiprocessing_context` | 启动加载进程 | 输入值 | 默认 `spawn`，可用系统支持的启动方式或 `null`（平台默认） |
| `--steps` | 参数更新总步数 | 输入值 | 默认 `100000`，正整数 |
| `--log_freq` | 记录训练指标的步数间隔 | 输入值 | 默认 `200`，整数，非正数关闭定期记录 |
| `--eval_steps` | 计算留出集损失的步数间隔 | 输入值 | 默认 `0`（关闭），正整数要求 `eval_split > 0` |
| `--eval_seed` | 固定验证随机性 | 输入值 | 默认 `null`，可传 0 至 4294967295 的整数 |
| `--max_eval_samples` | 限制验证样本总数，按任务分配 | 输入值 | 默认 `0`（全部），非负整数 |
| `--eval_use_ema` | 以滑动平均权重验证并选择最佳检查点 | 行为控制 | 默认 `false`，布尔值，启用需配置 EMA |
| `--env_eval_freq` | 仿真评估间隔 | 输入值 | 默认 `20000` 步，`0` 关闭，本例未配置仿真环境 |
| `--tolerance_s` | 匹配数据时间戳的容差 | 输入值 | 默认 `0.0001` 秒，非负浮点数 |
| `--save_checkpoint` | 保存检查点 | 行为控制 | 默认 `true`，布尔值 |
| `--save_freq` | 定期保存的步数间隔 | 输入值 | 默认 `20000`，整数，非正数取消定期保存，末步仍保存 |
| `--keep_best_and_last` | 仅保留最佳和最近的受管检查点 | 行为控制 | 默认 `false`，布尔值，需启用保存且 `eval_steps > 0` |
| `--checkpoint_format` | 模型文件格式 | 输出格式 | 默认 `safetensors`，`dcp` 和 `safetensors_dcp` 仅限分片训练 |
| `--save_checkpoint_to_hub` | 逐次上传检查点 | 行为控制 | 默认 `false`，布尔值，启用需 `--policy.repo_id` |
| `--rename_map` | 映射观测键名 | 输入值 | 默认空字典，旧名到新名的字符串映射，仅限已有模型 |
| `--use_policy_training_preset` | 使用 ACT 优化预设 | 行为控制 | 默认 `true`，布尔值，关闭时须同时提供优化器和调度器 |
| `--optimizer.type` | 选择[优化器](../../src/lerobot/optim/optimizers.py) | 输入值 | 默认按 ACT 预设用 `adamw`，自定义时选已注册名称 |
| `--optimizer.lr` | 自定义 AdamW 学习率 | 输入值 | 默认 `1e-3`，非负数，ACT 预设改用 `--policy.optimizer_lr` |
| `--optimizer.weight_decay` | 自定义 AdamW 权重衰减 | 输入值 | 默认 `1e-2`，非负数，ACT 预设改用 `--policy.optimizer_weight_decay` |
| `--optimizer.betas` | AdamW 一、二阶矩系数 | 输入值 | 默认 `[0.9, 0.999]`，两个介于 0（含）与 1（不含）之间的数 |
| `--optimizer.eps` | AdamW 数值稳定项 | 输入值 | 默认 `1e-8`，非负数 |
| `--optimizer.grad_clip_norm` | AdamW 梯度裁剪阈值 | 输入值 | 默认 `10.0`，浮点数 |
| `--optimizer.fused` | 融合 AdamW 运算 | 行为控制 | 默认 `null`，可传布尔值，ACT 预设改用 `--policy.optimizer_fused` |
| `--scheduler.type` | 选择[学习率调度器](../../src/lerobot/optim/schedulers.py) | 输入值 | ACT 预设无调度器，自定义时选已注册名称 |
| `-h`、`--help` | 打印所选配置的帮助 | 标准输出 | 默认关闭，传入显示 |

<a id="table-14"></a>

表 14 lerobot_train [滑动平均参数](../../src/lerobot/optim/ema.py)

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--ema.type` | 启用指数滑动平均（EMA） | 输入值 | 默认不启用，配置后默认 `warmup`，另有 `constant`、`power` |
| `--ema.update_after_step` | 开始平均前的更新次数 | 输入值 | 默认 `0`，非负整数 |
| `--ema.inv_gamma` | warmup 的逆尺度 | 输入值 | 默认 `1.0`，正数 |
| `--ema.power` | warmup 的指数 | 输入值 | 默认 `0.75`，正数 |
| `--ema.min_decay` | warmup 衰减下限 | 输入值 | 默认 `0`，介于 0 和上限之间 |
| `--ema.max_decay` | warmup 衰减上限 | 输入值 | 默认 `0.9999`，介于下限和 1 之间 |
| `--ema.decay` | constant 的固定衰减 | 输入值 | 默认 `0.999`，范围 `[0, 1]` |
| `--ema.sigma_rel` | power 的相对标准差 | 输入值 | 默认 `0.1`，范围 `(0, 1/√12]` |

<a id="table-15"></a>

表 15 lerobot_train [Trackio 记录参数](../../src/lerobot/configs/default.py#L165)（[运行命名](../../src/lerobot/common/trackio_utils.py#L71)）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--trackio.enable` | 记录指标 | 行为控制 | 默认 `false`，布尔值 |
| `--trackio.project` | 选择项目 | 输入值 | 默认 `lerobot`，字符串 |
| `--trackio.run_name` | 指定运行名 | 输入值 | 默认 `任务名-8位随机ID`，字符串，示例取输出目录名 |
| `--trackio.resume` | 选择同名运行处理方式 | 输入值 | 续训且保存过运行名时默认 `allow`，其余默认 `never`，另有 `must` |
| `--trackio.capture_console` | 保存终端输出 | 行为控制 | 默认 `true`，布尔值 |
| `--trackio.disable_artifact` | 禁止上传模型产物 | 行为控制 | 默认 `true`，布尔值 |
| `--trackio.space_id` | 同步至 Space | 输出仓库 | 默认未设置，Space ID |
| `--trackio.private` | 设置 Space 可见性 | 行为控制 | 默认 `null`，布尔值 |

</details>

<details>
<summary>双卡并行和混合精度参数</summary>

<a id="table-16"></a>

表 16 lerobot_train [并行参数](../../src/lerobot/configs/parallelism.py)（[训练限制](../../src/lerobot/configs/train.py#L424)）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--parallelism.dp_replicate` | 数据并行副本数 | 输入值 | 默认 `1`，正整数，普通 DDP 自动匹配进程数 |
| `--parallelism.dp_shard` | 分片数 | 输入值 | 默认 `1`（不分片），正整数或 `-1` 自动推断 |
| `--parallelism.context_parallel.ring_degree` | 环形上下文并行度 | 输入值 | 默认且仅支持 `1` |
| `--parallelism.context_parallel.ulysses_degree` | Ulysses 并行度 | 输入值 | 默认且仅支持 `1` |
| `--parallelism.cfg_parallel` | 无分类器引导并行度 | 输入值 | 训练默认且仅支持 `1` |

<a id="table-17"></a>

表 17 lerobot_train [Accelerator 参数](../../src/lerobot/configs/accelerator.py)（单机 DDP）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--accelerator.mixed_precision` | 选择训练精度 | 输入值 | 默认 `no`，可选 `fp16`、`bf16` |
| `--accelerator.gradient_accumulation.steps` | 每次更新累积的批数 | 输入值 | 默认 `1`，正整数 |
| `--accelerator.gradient_accumulation.sync_each_batch` | 每批都同步梯度 | 行为控制 | 默认 `false`，布尔值 |
| `--accelerator.ddp.find_unused_parameters` | 检测未参与反向传播的参数 | 行为控制 | 默认 `true`，布尔值 |
| `--accelerator.ddp.gradient_as_bucket_view` | 让梯度共享通信缓冲区 | 行为控制 | 默认 `false`，布尔值 |
| `--accelerator.ddp.static_graph` | 使用静态图 | 行为控制 | 默认 `false`，布尔值 |
| `--accelerator.init_process_group.backend` | 通信后端 | 输入值 | 默认 `nccl`，后端名或 `null` |
| `--accelerator.init_process_group.init_method` | 初始化地址 | 输入值 | 默认未指定，接受初始化 URL |
| `--accelerator.init_process_group.timeout` | 通信超时 | 输入值 | 默认由后端决定，正整数秒 |
| `--accelerator.grad_scaler.init_scale` | FP16 初始梯度缩放倍数 | 输入值 | 默认 `65536`，正数 |
| `--accelerator.grad_scaler.growth_factor` | FP16 缩放增长倍数 | 输入值 | 默认 `2`，大于 1 |
| `--accelerator.grad_scaler.backoff_factor` | FP16 缩放回退倍数 | 输入值 | 默认 `0.5`，介于 0 和 1 之间 |
| `--accelerator.grad_scaler.growth_interval` | FP16 缩放增长间隔 | 输入值 | 默认 `2000`，正整数 |
| `--accelerator.compile.enabled` | 模型编译开关 | 行为控制 | 此版本仅支持默认 `false` |
| `--accelerator.activation_checkpointing.mode` | 激活检查点模式 | 输入值 | 此版本仅支持默认 `none` |

</details>

<details>
<summary>日志管道和 tee 参数</summary>

<a id="table-18"></a>

表 18 Bash 重定向和 GNU tee 参数（本机 tee 手册）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `2>&1` | 将标准错误并入标准输出 | 输出重定向 | 省略时两路独立，示例将两者都送入管道 |
| `stdin` | 读取管道输出 | 输入流 | 默认标准输入，示例接收训练日志 |
| `stdout` | 同步显示日志 | 输出流 | 默认标准输出，示例为终端 |
| `FILE ...` | 另存日志 | 输出文件 | 默认不另存，接受一个或多个文件路径，覆盖同名文件 |
| `-a`、`--append` | 追加写入 | 行为控制 | 默认覆盖，传入改为追加 |
| `-i`、`--ignore-interrupts` | 忽略中断信号 | 行为控制 | 关闭，传入启用 |
| `-p` | 处理管道提前关闭 | 行为控制 | 默认关闭，传入相当于 `--output-error=warn-nopipe` |
| `--output-error` | 处理写入失败 | 行为控制 | 省略时管道错误立即退出，其他错误报错，裸选项为 `warn-nopipe`，另支持 `warn`、`exit`、`exit-nopipe` |
| `--help` | 打印帮助 | 标准输出 | 默认关闭，传入显示 |
| `--version` | 打印版本 | 标准输出 | 默认关闭，传入显示 |

</details>

<a id="sec-4"></a>

## 4 使用已有检查点

<a id="sec-4-1"></a>

### 4.1 微调已有模型

- **模型**  将 `act_base` 指向 `checkpoints/` 下 `best`、`last` 或具体步数目录中的 `pretrained_model/`。保留 `config.json`、`model.safetensors` 和处理器文件。
- **数据**  将 `act_data` 指向原数据目录或兼容的新目录。

相机键、关节顺序、单位和维度须与检查点一致，7 维与含右夹爪的 8 维模型不能混用。沿用原模型的观测帧数和动作块长度。换数据时按[第 3 节](#sec-3)重新准备统计量，[微调会用当前数据的统计量更新处理器](../../src/lerobot/scripts/lerobot_train.py#L839)。

微调使用新优化器，从第 0 步开始，学习率为 `1e-6`，每 1,000 步验证并保存。要保留优化器和步数，请改用[续训](#sec-4-2)。

`--policy.path` 与 `--policy.type` [互斥](../../src/lerobot/configs/parser.py#L337)。示例从[完整模型](../../src/lerobot/policies/factory.py)加载权重，用 `--policy.pretrained_backbone_weights=null` 跳过骨干初始化。

```bash
# 填入已有模型目录
act_base="outputs/train/act_rm75b_joints_<旧时间戳>/checkpoints/best/pretrained_model"

# 填入微调数据目录
act_data="/path/to/prepared/umi-joints-passed"

# 用本地时间生成本次运行目录名
act_run="outputs/train/act_rm75b_joints_finetune_$(
  # 将时间格式化到纳秒
  date \
    +%Y%m%d_%H%M%S_%N
)"

# 让训练失败反映在日志管道的退出状态中
set \
  -o pipefail

# 只创建父目录，运行目录由训练脚本创建
mkdir \
  -p \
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

检查点保存在 `$act_run/checkpoints/`，日志写入 `$act_run.log`。其余参数见[第 3.2 节](#sec-3-2)。

<a id="table-19"></a>

表 19 微调新增变量

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `act_base` | 指定已有 ACT 模型 | 输入目录 | 本例必填，替换旧时间戳或整个路径 |

<a id="sec-4-2"></a>

### 4.2 恢复中断的训练

保留原运行目录下完整的 `checkpoints/`，包括 `last` 所指目录中的 `training_state/`、`pretrained_model/` 和[验证协议](../../src/lerobot/scripts/lerobot_train.py#L716)。把 `act_run` 改为原运行目录。续训会[恢复优化器和步数](../../src/lerobot/common/train_utils.py)，不要同时传入优先级更高的 [`--policy.path`](../../src/lerobot/configs/train.py#L253)。

```bash
# 填入中断任务的运行目录
act_run="outputs/train/<运行目录名>"

# 保留训练进程的失败状态
set \
  -o pipefail

# 从最近的检查点恢复双卡训练
CUDA_VISIBLE_DEVICES=0,1 uv run \
  --locked \
  --extra training \
  torchrun \
  --standalone \
  --nproc-per-node=2 \
  -m \
  lerobot.scripts.lerobot_train \
  --resume=true \
  --config_path="$act_run/checkpoints/last/pretrained_model/train_config.json" 2>&1 |
# 显示续训输出并追加到原日志
tee \
  -a \
  "$act_run.log"
```

检查点继续保存在原运行目录，训练总步数沿用 `train_config.json` 的设置。

<a id="sec-5"></a>

## 5 查看训练曲线

训练启用 `--trackio.enable=true` 后，在训练主机上用同一账户另开终端，进入仓库根目录。若设置过 `TRACKIO_DIR` 或 `HF_HOME`，沿用训练时的值。[Trackio 日志](../../src/lerobot/common/trackio_utils.py)

**仅在可信局域网使用 `0.0.0.0`。** 只分享只读链接，保管好含 `write_token` 的写入链接。仅在本机查看时可把监听地址改为 `127.0.0.1`。

```bash
# 启动可从局域网访问的 Trackio 仪表盘
uv run \
  --locked \
  --extra training \
  trackio show \
  --project lerobot \
  --host 0.0.0.0
```

1. 保持终端运行，复制 `Trackio UI launched at` 后的只读链接。跨机器访问时，只把主机名换成训练主机的局域网 IPv4 地址，保留实际端口和查询参数，例如 `http://192.168.1.20:7860/?project=lerobot`。
2. 在 `lerobot` 项目中选择与输出目录同名的运行，查看 `train/loss`、`train/l1_loss` 和 `train/kld_loss`。`eval/eval_loss` 用于选择 `best`，新训示例每 2000 步更新，微调每 1000 步更新。
3. 若打不开，确认没有把 `localhost` 或 `127.0.0.1` 当作远程地址，再检查两台机器能否互通、训练主机防火墙是否允许该 TCP 端口入站。[局域网示例](./DP_TCP相对位姿训练.md#sec-3-3)

<details>
<summary>Trackio 仪表盘参数和环境变量</summary>

<a id="table-20"></a>

表 20 trackio show 参数（[锁定版本 0.45.0](../../uv.lock#L7548)）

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

<a id="sec-6"></a>

## 6 离线评估

- **检查点**  保留模型权重、配置、处理器文件和 `train_config.json`。`split_manifest.json` 可放在模型目录或其上一级。训练配置与划分清单记录的数据集 ID 和本地路径须一致。[检查点解析](../../src/lerobot/utils/umi_evaluation.py#L39) · [模型加载](../../src/lerobot/export/package.py#L52)
- **原数据**  保持原目录可读。`meta/` 下应有 `info.json`、`stats.json`、`tasks.parquet` 和 `episodes/` 下的 Parquet 文件。评估只取无需补帧的完整窗口。每个留出回合至少需要 `n_obs_steps + chunk_size + windows_per_episode - 2` 帧。[元数据与窗口检查](../../src/lerobot/utils/umi_evaluation.py#L97)
- **帧数**  双帧观测、50 步动作块、每回合 8 个窗口时，至少要 **58 帧**。回合较短时可减小 `--windows-per-episode`，即使只取 1 个窗口也需要 51 帧。

同一终端可沿用 `act_run`。换终端时在仓库根目录取消下方赋值行的注释并填入运行目录。要评估最低验证损失的模型，把 `last` 改为 `best`。

```bash
# 换终端时指定要评估的训练或微调目录
# act_run="outputs/train/<运行目录名>"

# 在已保存的留出回合上评估最新检查点
HF_HUB_OFFLINE=1 uv run \
  --locked \
  --extra training \
  python \
  -m scripts.eval_act_handumi_joints \
  --checkpoint "$act_run/checkpoints/last" \
  --device cuda:0
```

终端显示留出回合数、窗口总数和各关节的平均绝对误差（MAE）、绝对误差第 95 百分位（P95），单位为度。新训示例分别统计执行窗口（前 10 步）和完整动作块（50 步）。8 维模型还显示右夹爪归一化开度的 MAE。

<a id="table-21"></a>

表 21 [关节角离线评估脚本](../../scripts/eval_act_handumi_joints.py)参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `python -m` | 按模块名运行评估入口 | 输入值 | 使用 `-m` 时须指定模块名，本例为 `scripts.eval_act_handumi_joints` |
| `HF_HUB_OFFLINE` | 禁止 Hugging Face Hub 请求 | 环境变量 | 默认未设置，回退到 `TRANSFORMERS_OFFLINE`，`1`、`ON`、`YES`、`TRUE` 启用，仅约束 Hub |
| `--checkpoint` | 指定检查点 | 输入目录 | 必填，`last`、`best`、具体步数目录或模型子目录，传步数目录时按 `eval_use_ema` 选权重 |
| `--device` | 指定推理设备 | 输入值 | 默认 `cuda:0`，可传 `cpu` 或可见的 CUDA 设备名 |
| `--windows-per-episode` | 每个留出回合等间隔抽取的窗口数 | 输入值 | 默认 `8`，正整数，不超过最短回合可用的完整窗口数 |
| `--batch-size` | 每批推理的窗口数 | 输入值 | 默认 `1`，正整数 |
| `-h`、`--help` | 打印脚本帮助 | 标准输出 | 默认关闭，传入显示 |

<a id="sec-7"></a>

## 7 部署双帧模型时的输入要求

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
- [表 5a 多次采集的数据合并参数](#table-5a)
- [表 6 Bash 路径变量](#table-6)
- [表 7 GNU date 参数（本机 date 手册）](#table-7)
- [表 8 Bash set 参数（本机 Bash 内置帮助）](#table-8)
- [表 9 GNU mkdir 参数（本机 mkdir 手册）](#table-9)
- [表 10 torchrun 启动参数（PyTorch 2.15.0 的 `torch.distributed.run`）](#table-10)
- [表 11 lerobot_train 数据集参数（加载逻辑）](#table-11)
- [表 12 lerobot_train ACT 参数和策略通用参数](#table-12)
- [表 13 lerobot_train 训练与保存参数（命令行解析）](#table-13)
- [表 14 lerobot_train 滑动平均参数](#table-14)
- [表 15 lerobot_train Trackio 记录参数（运行命名）](#table-15)
- [表 16 lerobot_train 并行参数（训练限制）](#table-16)
- [表 17 lerobot_train Accelerator 参数（单机 DDP）](#table-17)
- [表 18 Bash 重定向和 GNU tee 参数（本机 tee 手册）](#table-18)
- [表 19 微调新增变量](#table-19)
- [表 20 trackio show 参数（锁定版本 0.45.0）](#table-20)
- [表 21 关节角离线评估脚本参数](#table-21)
