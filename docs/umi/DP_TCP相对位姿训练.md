# DP TCP 相对位姿训练

## 目录

- [1 安装训练依赖](#sec-1)
- [2 数据转换](#sec-2)
  - [2.1 原始采集数据转换为 LeRobot 关节数据集](#sec-2-1)
  - [2.2 转换为相对回合起始 TCP 数据集](#sec-2-2)
  - [2.3 转换已合并的抓取数据集](#sec-2-3)
  - [2.4 检查转换结果](#sec-2-4)
- [3 训练](#sec-3)
  - [3.1 从头多卡训练](#sec-3-1)
  - [3.2 微调已有模型](#sec-3-2)
  - [3.3 查看训练曲线](#sec-3-3)
  - [3.4 查看训练结果及检查点](#sec-3-4)
- [4 离线评估](#sec-4)
  - [4.1 运行离线评估](#sec-4-1)
  - [4.2 查看评估结果](#sec-4-2)
- [附录](#appendix)
  - [表格名录](#table-index)

在仓库根目录用 Bash 操作。本文使用 RM75B 的夹爪抓取中心 TCP，训练 Diffusion Policy（DP）根据前一帧和当前帧的右腕图像、实测位姿和夹爪开度，预测回合起始坐标系中的目标位姿与开度。

- 有原始记录时，从[原始采集数据转换](#sec-2-1)开始。
- 已有单份关节数据集时，直接[转换 TCP](#sec-2-2)。已有合并的抓取数据集时，直接看[合并数据转换](#sec-2-3)。
- 已有七维 TCP 数据集时，先[核对输出](#sec-2-4)，再选择[新训](#sec-3-1)或[微调](#sec-3-2)。

<a id="sec-1"></a>

## 1 安装训练依赖

使用 Linux、Python 3.12+、uv、FFmpeg 和支持 CUDA 的 PyTorch 环境。双卡示例使用机器 GPU 0、1。确保 `.venv`、`outputs/` 和转换输出的父目录可写。第一步转换还需在原始录制的上级目录创建锁文件。[项目依赖](../../pyproject.toml) · [录制锁](../../src/lerobot/utils/umi_record.py)

`uv sync` 默认清理项目环境中多余的包。新训首次初始化 ResNet18 时需要能读取或下载 ImageNet 权重。[策略配置](../../src/lerobot/policies/diffusion/configuration_diffusion.py)

```bash
# 按仓库锁文件安装数据转换、扩散策略、训练和 Trackio 依赖
uv sync \
  --locked \
  --extra diffusion \
  --extra training
```

后续 `uv run --no-sync` 复用这个环境。切换到新终端后，先回到仓库根目录。

<a id="table-1"></a>

表 1 uv 依赖选项

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--locked` | 校验 [uv.lock](../../uv.lock) | 行为控制 | 默认允许更新，传入后锁文件缺失或过期会报错 |
| `--extra` | 选择可选依赖组 | 输入值 | 默认不选，可重复。这里用 `diffusion` 和包含 `dataset` 的 `training` |

<details>
<summary>展开 uv sync 和 uv run 的其他通用选项</summary>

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

执行前，请将命令中的 `<…>` 整体替换为实际路径。使用默认输出目录时，省略 `--output` 及其参数。

两个转换步骤都要求输出目录尚不存在，且位于输入目录之外。保留原分辨率图像会占用磁盘空间，完整抓放示例的中间数据约 13 GiB，另为 TCP 数据预留至少同等空间。已存在的目录可核对后复用。

<a id="sec-2-1"></a>

### 2.1 原始采集数据转换为 LeRobot 关节数据集

先停止录制。检查原始目录中的 `meta/info.json`、`episodes/` 和实测 TCP 数据。此处使用完整抓放任务，保留原始的下一帧实测标签。[原始转换脚本](../../scripts/convert_umi_record_to_lerobot.py)

```bash
# 将指定录制转换为完整抓放任务的 LeRobot v3.0 关节数据集
uv run --no-sync python scripts/convert_umi_record_to_lerobot.py \
  <原始采集数据目录> \
  --output <关节数据集输出目录，默认在同级创建 lerobot_<源目录名>> \
  --stage full \
  --action-source future_state
```

本机示例共录制 110 个回合，跳过夹爪开合不完整的 34、35、78 号回合。中间数据保留 107 个回合、56,033 帧。检查 `meta/handumi_convert.json` 中的 `source_episode_indices`、`skipped_episodes` 和 `action_source`。

<details>
<summary>展开 uv run 启动参数</summary>

<a id="table-4"></a>

表 4 uv run 专用参数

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

表 5 原始录制转换参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `source` | 指定录制来源 | 输入目录 | 必填位置参数，原始目录或含 `raw/` 的推理会话 |
| `--output` | 保存关节数据集 | 输出目录 | 默认同级 `lerobot_<源目录名>`，分段时追加 `_pick` 或 `_place` |
| `--stage` | 选择任务阶段 | 输入值 | 默认 `full`，另支持 `pick`、`place` |
| `--segments` | 指定[分段标注](./UMI抓取与放置数据拆分.md) | 输入文件 | 分段时必填 JSON，`full` 时省略 |
| `--action-source` | 指定下一帧关节标签来源 | 输入值 | 默认 `future_state` 取实测状态。`command` 取下发指令，后续 TCP 转换不接受该模式 |
| `--eval-split` | 关节统计使用的验证集比例 | 输入值 | 默认 `0.1`，仅剩一个回合时默认 `0`。验证回合不参与状态和动作统计 |
| `--eval-split-strategy` | 选择验证回合 | 输入值 | 默认 `random`，可选 `tail` |
| `--eval-split-seed` | 随机划分种子 | 输入值 | 默认 `1000` |
| `--workers` | 并行处理回合 | 输入值 | 正整数，默认取可用 CPU 数与 32 的较小值，实际不超过保留回合数 |
| `-h`、`--help` | 显示帮助后退出 | 标准输出 | 默认关闭，传入启用 |

<a id="sec-2-2"></a>

### 2.2 转换为相对回合起始 TCP 数据集

确认 `observation.actual_tcp` 是基座系中已标定的夹爪抓取中心，顺序为 `[x, y, z, qx, qy, qz, qw]`，每帧 `observation.tcp_valid[0]` 均为 1。脚本不会估算工具偏移或用 `target_tcp` 补缺失值。[TCP 转换脚本](../../scripts/convert_umi_lerobot_to_tcp.py)

```bash
# 将完整抓放数据转换到每个回合首帧的 TCP 坐标系
uv run --no-sync python scripts/convert_umi_lerobot_to_tcp.py \
  <LeRobot 格式的关节数据集目录> \
  --output <TCP 数据集输出目录，默认在同级创建 <源目录名>_tcp> \
  --workers 32
```

<a id="table-6"></a>

表 6 TCP 转换参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `source` | 指定关节数据集 | 输入目录 | 必填位置参数，RM75B、LeRobot v3.0、30 FPS、内嵌右腕图像，需有单份或合并来源记录 |
| `--output` | 保存七维 TCP 数据集 | 输出目录 | 默认在同级创建 `<源目录名>_tcp` |
| `--workers` | 并行转换回合的线程数 | 输入值 | 正整数，默认 `32`，设为 `1` 时串行处理。内存不足时调小 |
| `--eval-split` | 按任务留出完整回合 | 输入值 | 默认 `0.1`，范围 `[0, 1)`，每个任务向上取整。须保留训练回合，本文训练还要求有验证回合 |
| `--eval-split-strategy` | 选择留出方式 | 输入值 | 默认 `random` 随机划分，`tail` 留出每个任务尾部回合 |
| `--eval-split-seed` | 固定随机划分 | 输入值 | 默认整数 `1000`，仅随机划分使用 |
| `-h`、`--help` | 显示帮助后退出 | 标准输出 | 默认关闭，传入启用 |

每个回合单独计算 `T_rel(t) = inverse(T_actual(0)) × T_actual(t)`，同时变换位置和旋转。每条样本的状态取当前帧，动作取下一帧，两者使用同一固定坐标系。夹爪取对应帧的归一化实测开度。[坐标变换](../../src/lerobot/processor/relative_pose_processor.py)

- `observation.state[t]` 为当前帧的 `[x, y, z, rx, ry, rz, gripper]`。单位依次为米、弧度和 0～1 开度。回合首帧前六维为 0。
- `action[t]` 为同回合下一帧的七维目标，首个动作可以非零。执行时按固定起点解释目标，不能把预测逐帧累加。
- 每个中间回合的最后一行只提供上一步动作，输出减少一行。转换遇到无效数据会中止，按提示的回合和帧号检查源记录后重试。

<a id="sec-2-3"></a>

### 2.3 转换已合并的抓取数据集

仅训练抓取时可直接使用已合并的抓取关节数据集。检查 `meta/handumi_merge.json` 中 `action_source` 为 `future_state`。每段抓取都用自身首帧作为起点。[合并脚本](../../scripts/merge_umi_lerobot.py)

```bash
# 将已合并的抓取回合转换为独立的 TCP 数据集
uv run --no-sync python scripts/convert_umi_lerobot_to_tcp.py \
  <已合并的 LeRobot 格式抓取关节数据集目录> \
  --output <TCP 数据集输出目录，默认在同级创建 <源目录名>_tcp>
```

参数见[表 6](#table-6)。训练前将所用 YAML 的 `dataset.root` 改为 `<合并抓取数据转换后的 TCP 数据集目录>`，`dataset.repo_id` 改为 `handumi/<TCP 数据集输出目录名>`。

<a id="sec-2-4"></a>

### 2.4 检查转换结果

下表列出两份示例数据集按默认[划分规则](../../src/lerobot/datasets/factory.py)推算的转换结果。实际结果以转换终端输出和 `meta/handumi_tcp.json` 为准。

<a id="table-7"></a>

表 7 转换验收数量

| **数据集** | **回合** | **输入帧** | **输出帧** | **训练回合** | **验证回合** |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整抓放 | 107 | 56,033 | 55,926 | 96 | 11 |
| 合并抓取 | 159 | 46,090 | 45,931 | 143 | 16 |

- 在 `meta/info.json` 确认状态和动作均为 `float32[7]`，`observation.images.right_wrist` 为 `image[1080,1920,3]`。原始 JPEG 保存在 Parquet 内，转换时不缩放。
- 在 `meta/fastumi.json` 确认 `pose_frame=episode_start_tcp`、`tcp_definition=gripper_grasp_center`、`action_time_reference=actual_tcp[t+1]`，状态和动作布局均为 `xyz_rotvec_gripper`。
- 在 `meta/handumi_tcp.json` 核对来源、删减帧数和训练／验证编号。`meta/stats.json` 中状态与动作只统计训练回合。训练入口会再次划分，但直接使用已有统计量。修改划分参数时须按新参数重新转换到新目录，并同步更新 YAML。

<a id="sec-3"></a>

## 3 训练

<a id="sec-3-1"></a>

### 3.1 从头多卡训练

打开[新训 YAML](../../scripts/config/umi/dp_rm75b_tcp_train.yaml)，核对 `gpu_ids`，将 `dataset.root` 设为[第 2.2 节](#sec-2-2)输出的 TCP 数据集目录，将 `dataset.repo_id` 设为 `handumi/<TCP 数据集输出目录名>`。只训练抓取时按[第 2.3 节](#sec-2-3)修改路径和标识。

保持 `policy.use_relative_pose: false` 和 `policy.serial_observation: false`。模型使用真实的前一帧和当前帧，回合起点缺少历史时重复首帧。新训时将 1080×1920 的图像等比缩放至 180×320（高×宽），保留 16:9 画幅，无需补黑边。微调从检查点继承缩放设置。训练批次另做颜色增强。[加载器](../../src/lerobot/datasets/factory.py) · [等比缩放](../../src/lerobot/transforms/image_resize.py) · [DP 配置](../../src/lerobot/policies/diffusion/configuration_diffusion.py)

**新训前检查缓存空间。** 新训 YAML 开启了[图像缓存](../../src/lerobot/datasets/image_cache.py)。首次运行会在训练和验证划分前缓存全部 RGB 帧，后续运行可复用。缓存只保存缩放结果，随机颜色增强仍在训练时执行。

每份缓存约需 `总帧数 × RGB 相机数 × 3 × 高 × 宽 × 4` 字节。以 45,931 帧、180×320 为例，单相机约需 29.6 GiB，双相机约需 59.1 GiB。更换数据或缩放尺寸可能生成新的缓存文件。空间不足时构建会报错，可将 YAML 中的 `dataset.image_cache.enable` 设为 `false`，或用 `dataset.image_cache.root` 指向其他磁盘。

```bash
# 按新训 YAML 在两张 GPU 上启动 DDP 训练
bash scripts/train_dp_handumi_tcp.sh \
  --config_path scripts/config/umi/dp_rm75b_tcp_train.yaml
```

确认终端显示两张可见 GPU、`--nproc-per-node=2` 和新的 `--output_dir`。对照输出目录的 `split_manifest.json` 和数据集的 `meta/handumi_tcp.json`，确认训练、验证回合编号一致。[启动脚本](../../scripts/train_dp_handumi_tcp.sh) · [GPU 选择与输出目录](../../scripts/launch_handumi_training.py)

<a id="table-8"></a>

表 8 训练启动参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--config_path` | 读取 YAML，支持空格或等号传值 | 输入文件 | 默认未指定。本文使用 `.yaml` 或 `.yml`，禁止混用目录参数、配方或实验变量 |
| 数据集目录（位置参数） | 使用脚本内置双卡配方 | 输入目录 | 无 YAML 时必填。内置配方未启用本流程的 180×320 缩放 |
| `--recipe` | 选择内置配方 | 行为控制 | 仅目录模式可用，默认 `regularized`，可选 `baseline` |
| `TRAINING_RECIPE_VARIANT` | 控制基线对照实验 | 环境变量 | 默认为空，仅 `baseline` 支持 `small_only` 或 `color_only` |
| `-h`、`--help` | 显示用法后退出 | 标准输出 | 默认关闭，传入启用 |

<a id="table-9"></a>

表 9 新训与微调常用 YAML 配置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `gpu_ids` | 指定机器 GPU 编号，覆盖继承的 `CUDA_VISIBLE_DEVICES` | 输入值 | 示例 `[0, 1]`，可改为 `[0]` 或其他不重复的非负整数列表。省略时保留可见设备并启动两进程 |
| `dataset.root` | 定位 TCP 数据 | 输入目录 | 填写 `<TCP 数据集目录>`，相对路径以仓库根目录为基准。省略时按数据集标识查找缓存或 Hub |
| `dataset.repo_id` | 标识数据集 | 输入值 | 必填，本文使用 `handumi/<TCP 数据集输出目录名>` |
| `dataset.eval_split` | 留出验证回合 | 输入值 | 框架默认 `0`，示例 `0.1`，启用验证时须大于 0 且小于 1 |
| `dataset.eval_split_strategy` | 选择回合划分方式 | 输入值 | 框架默认 `tail`，示例 `random` |
| `dataset.eval_split_seed` | 固定随机划分 | 输入值 | 默认整数 `1000` |
| `dataset.image_cache.enable` | 缓存等比缩放后的 RGB 帧 | 输入值 | 默认 `false`，新训 YAML 显式开启，微调默认关闭 |
| `dataset.image_cache.root` | 存放图像缓存 | 输出目录 | 默认 `outputs/cache/images`，可改到空间充足的本地磁盘 |
| `dataset.image_cache.num_workers` | 构建缓存的线程数 | 输入值 | 默认 32，正整数，独立于数据加载进程数 |
| `accelerator.mixed_precision` | 设置混合精度 | 输入值 | 新训使用 `bf16`，微调默认关闭。GPU 不支持 BF16 时可设为 `"no"` |
| `batch_size` | 每卡每批样本数 | 输入值 | 默认 8，新训每卡 256（双卡共 512），微调每卡 128（双卡共 256）。显存不足时调小 |
| `num_workers` | 每个训练进程的数据加载进程数 | 输入值 | 默认 4，非负整数，0 表示主进程读取 |
| `steps` | 训练总步数 | 输入值 | 默认 100000，新训 19466，微调 5000，正整数 |
| `policy.optimizer_lr` | 设置策略预设的学习率 | 输入值 | DP 默认 `1e-4`，微调示例 `1e-5`，正数 |
| `job_name` | 设置输出目录和曲线名称前缀 | 输入值 | 可填字符串。省略时本启动器以 `dp_handumi_tcp_yaml` 命名输出目录 |

<details>
<summary>展开图像增强、动作窗口、验证和保存配置</summary>

配置来源见[数据集](../../src/lerobot/configs/default.py)、[图像增强](../../src/lerobot/transforms/transforms.py)、[策略](../../src/lerobot/policies/diffusion/configuration_diffusion.py)、[训练](../../src/lerobot/configs/train.py)和 [EMA](../../src/lerobot/optim/ema.py)。

<a id="table-10"></a>

表 10 YAML 中的策略与训练设置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `policy.type` | 创建新策略 | 输入值 | 新训填 `diffusion`，微调改用 `policy.path` |
| `policy.use_relative_pose` | 额外启用当前帧相对变换 | 行为控制 | 布尔值，本流程保持默认 `false` |
| `policy.serial_observation` | 重复当前观测 | 行为控制 | 布尔值，本流程保持默认 `false` |
| `policy.n_obs_steps` | 输入观测帧数 | 输入值 | 默认 2，正整数 |
| `policy.resize_shape` | 设置模型图像尺寸 | 输入值 | 默认不缩放，新训 `[180, 320]`，微调继承检查点设置，按高、宽传正整数 |
| `policy.resize_mode` | 选择图像几何变换 | 输入值 | 默认 `stretch`，示例 `letterbox` |
| `policy.crop_ratio` | 缩放后裁剪比例 | 输入值 | 范围 `(0, 1]`，默认 1.0 保留整图 |
| `policy.horizon` | 预测动作序列长度 | 输入值 | 默认 64，本文评估要求 16 |
| `policy.n_action_steps` | 每轮选用的动作步数 | 输入值 | 默认 32，本文评估要求 8 |
| `policy.drop_n_last_frames` | 采样时排除回合尾部起点 | 输入值 | 默认 7，非负整数。此项不删除数据文件中的帧 |
| `policy.down_dims` | U-Net 各层通道数 | 输入值 | 默认 `[512, 1024, 2048]`，新训 `[256, 512, 1024]`，微调保留原模型结构 |
| `policy.noise_scheduler_type` | 选择扩散调度 | 输入值 | 支持 `DDPM`、`DDIM`，本文使用默认 `DDPM` |
| `policy.num_train_timesteps` | 扩散时间步数 | 输入值 | 正整数，本文训练和评估均为 100 |
| `policy.device` | 选择运行设备 | 输入值 | 默认自动选择，双卡和 GPU 增强使用 `cuda` |
| `policy.push_to_hub` | 训练后上传策略 | 行为控制 | 默认 `true`，示例显式关闭 |
| `dataset.image_transforms.enable` | 开启训练图像增强 | 行为控制 | 默认 `false`，示例 `true` |
| `dataset.image_transforms.backend` | 选择增强的执行位置 | 输入值 | 默认 `dataloader`，示例 `gpu` |
| `dataset.image_transforms.max_num_transforms` | 限制每帧增强次数 | 输入值 | 默认 3，示例 1，正整数 |
| `dataset.image_transforms.tfs` | 指定训练增强字典 | 输入值 | 省略时使用框架增强集合。示例只用权重 1 的 `ColorJitter`，亮度、对比度为 0.8～1.2，饱和度为 0.9～1.1 |
| `seed` | 训练随机种子 | 输入值 | 默认整数 1000，`null` 表示不固定 |
| `eval_steps` | 计算留出回合损失的间隔 | 输入值 | 默认 0 关闭，示例每 500 步 |
| `eval_seed` | 固定验证噪声 | 输入值 | 默认未设置，示例 1000，范围 0～2³²−1 |
| `ema.type` | 维护指数移动平均权重 | 输入值 | 默认不启用 EMA，示例 `warmup`，另支持 `constant`、`power` |
| `eval_use_ema` | 用 EMA 损失选择最佳权重 | 行为控制 | 默认 `false`，示例 `true`，需启用 EMA |
| `save_freq` | 定期保存步数间隔 | 输入值 | 默认 20000，示例 2000，正整数 |
| `log_freq` | 记录训练指标的间隔 | 输入值 | 默认 200，非正数关闭定期记录 |
| `env_eval_freq` | 环境评估间隔 | 输入值 | 默认 20000，示例 0 关闭环境评估 |
| `keep_best_and_last` | 保留最佳和最新检查点 | 行为控制 | 默认 `false`，示例 `true`，需保存并定期验证 |
| `trackio.enable` | 记录曲线 | 行为控制 | 默认 `false`，示例 `true` |

</details>

<a id="sec-3-2"></a>

### 3.2 微调已有模型

打开[微调 YAML](../../scripts/config/umi/dp_rm75b_tcp_finetune.yaml)，将 `policy.path` 设为 `<训练输出目录>/checkpoints/best/pretrained_model_ema`，保留配置、权重和处理器文件。若换数据，同步修改[表 9](#table-9)中的路径、标识和划分设置。

只使用相机键、标定、七维布局、下一帧动作时序和双帧预处理都一致的检查点。微调继承原模型配置，使用当前数据的统计量和新优化器，从第 0 步开始。[配置加载](../../src/lerobot/configs/parser.py) · [训练处理器](../../src/lerobot/scripts/lerobot_train.py)

```bash
# 用已有 EMA 权重初始化新一轮双卡微调
bash scripts/train_dp_handumi_tcp.sh \
  --config_path scripts/config/umi/dp_rm75b_tcp_finetune.yaml
```

<a id="table-11"></a>

表 11 微调专用配置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `policy.path` | 加载已有策略及处理器 | 输入目录或标识 | 默认未设置。微调填本地模型目录或兼容的 Hub ID，移除 `policy.type` |
| `resume` | 恢复中断时的优化器和步数 | 行为控制 | 默认 `false`，微调保持关闭。[恢复逻辑](../../src/lerobot/configs/train.py) |

<a id="sec-3-3"></a>

### 3.3 查看训练曲线

在训练主机另开终端，进入同一仓库根目录，使用同一用户和缓存目录。[Trackio 版本](../../uv.lock#L7548) · [指标记录](../../src/lerobot/scripts/lerobot_train.py)

```bash
# 在本机浏览器查看 lerobot 项目的训练和验证指标
uv run --no-sync trackio show \
  --project lerobot \
  --host 127.0.0.1
```

打开终端输出的网址。若要在可信局域网中访问，将 `--host` 改为 `0.0.0.0`，浏览器使用训练主机的实际 IP 和终端显示的端口。

按[运行名称](../../src/lerobot/common/trackio_utils.py)选择 `dp_rm75b_tcp-<短 ID>` 或 `dp_rm75b_tcp_finetune-<短 ID>`。每 200 步看 `train/loss`，每 500 步比较 `eval/live_eval_loss` 和 `eval/ema_eval_loss`。本配置的 `eval/eval_loss` 取 EMA 损失，越低越好。

<details>
<summary>展开 Trackio 仪表盘选项和环境变量</summary>

<a id="table-12"></a>

表 12 Trackio 仪表盘参数与环境变量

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

记录新训或微调时终端显示的 `--output_dir`，下文用 `<训练输出目录>` 表示。[保存逻辑](../../src/lerobot/common/train_utils.py)

- `checkpoints/best` 指向留出损失最低的检查点，首次成功验证后才会出现。
- `checkpoints/last` 指向最新定期或最终检查点。

启用 `keep_best_and_last: true` 时，训练期间 `best` 和 `last` 是指向步数目录的软链接，手动删除步数目录会使链接失效。正常结束后，训练器将对应目录重命名为 `best` 和 `last`。若两者是同一步，`last` 链接到 `best`，只保存一份权重。续训时会自动恢复步数目录。
- 每个检查点内的 `pretrained_model/` 为当前权重，`pretrained_model_ema/` 为平滑权重。保留同目录的 `split_manifest.json` 和 `evaluation_protocol.json`。

<a id="sec-4"></a>

## 4 离线评估

<a id="sec-4-1"></a>

### 4.1 运行离线评估

将 `<训练输出目录>` 替换为待评估模型所在的新训或微调输出目录。为评估结果选择独立的新输出目录，避免覆盖已有结果。

检查训练数据仍在原路径，`meta/fastumi.json` 可读。本文要求七维动作、`use_relative_pose=false`、16 步预测、8 步执行、DDPM 训练和推理各 100 步。双帧配置下，每个验证回合至少需要 16 行才能抽取 8 个不同的完整执行窗口。[评估入口](../../scripts/eval_dp_handumi_tcp.py) · [窗口选择](../../src/lerobot/utils/umi_evaluation.py)

```bash
# 按检查点保存的验证回合清单评估最佳 EMA 权重
uv run --no-sync python scripts/eval_dp_handumi_tcp.py \
  --checkpoint "<训练输出目录>/checkpoints/best" \
  --output-dir "<评估结果输出目录>" \
  --device cuda:0
```

<a id="table-13"></a>

表 13 离线评估参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--checkpoint` | 加载模型和划分清单 | 输入目录 | 必填。`best`、`last` 或步数目录按 `eval_use_ema` 选权重，也可直接指定 `pretrained_model` 或 `pretrained_model_ema` |
| `--output-dir` | 保存评估 JSON | 输出目录 | 必填，不能与数据集或模型目录重叠。同名结果文件会被覆盖 |
| `--device` | 指定推理设备 | 输入值 | 默认 `cuda:0`，可用可见的 `cuda:N` 或 `cpu` |
| `--num-workers` | 并行读取样本 | 输入值 | 默认 4，非负整数，0 表示主进程读取 |
| `-h`、`--help` | 显示帮助后退出 | 标准输出 | 默认关闭，传入启用 |

<a id="sec-4-2"></a>

### 4.2 查看评估结果

评估使用随机种子 0、1、2。去噪损失覆盖全部有效验证样本。动作误差每个回合等距取 8 个窗口，每个窗口评估从当前时刻开始的 8 个动作。双帧模型的标签切片为 `action[:, 1:9]`，对应实测 TCP 的 `t+1` 到 `t+8`。

<a id="table-14"></a>

表 14 离线评估输出

| **文件** | **核对内容** |
| --- | --- |
| `manifest.json` | 模型路径、文件摘要、验证回合、采样窗口和随机种子 |
| `results.json` | `eval_loss.mean` 为去噪损失均值。`action_errors.overall` 给出位置欧氏误差 `position_m`（米）、旋转测地角 `rotation_rad`（弧度）和夹爪绝对误差 `gripper` 的均值与 p95 |
| `predictions.json` | 按种子、回合和全局锚点记录反归一化的八步预测 |

比较不同检查点前，先核对两份清单的数据、划分和窗口是否一致。离线误差衡量与示教轨迹的偏差，实机抓取成功率需另行验证。

<a id="appendix"></a>

## 附录

<a id="table-index"></a>

### 表格名录

- [表 1 uv 依赖选项](#table-1)
- [表 2 uv sync 专用参数](#table-2)
- [表 3 uv sync 与 uv run 通用参数（续表 1）](#table-3)
- [表 4 uv run 专用参数](#table-4)
- [表 5 原始录制转换参数](#table-5)
- [表 6 TCP 转换参数](#table-6)
- [表 7 转换验收数量](#table-7)
- [表 8 训练启动参数](#table-8)
- [表 9 新训与微调常用 YAML 配置](#table-9)
- [表 10 YAML 中的策略与训练设置](#table-10)
- [表 11 微调专用配置](#table-11)
- [表 12 Trackio 仪表盘参数与环境变量](#table-12)
- [表 13 离线评估参数](#table-13)
- [表 14 离线评估输出](#table-14)
