# HandUMI 抓取与放置数据拆分

## 目录

- [1 生成标注](#sec-1)
- [2 复核与修正](#sec-2)
- [3 转换抓取和放置数据集](#sec-3)
- [4 可选：转换完整任务](#sec-4)
- [附录](#appendix)
  - [表格名录](#table-index)

从一份 HandUMI 原始记录生成抓取（Pick）和放置（Place）两个 LeRobot v3 数据集。只需完整任务时，设置第 1 节的路径变量后直接跳到[第 4 节](#sec-4)。

在 Linux 仓库根目录使用 Bash、uv 和 [Python 3.12 及以上版本](../../pyproject.toml)，命令通过 `--extra dataset` 引入数据集依赖。先停止录制，确认能读取 [RM75B 30 fps 原始记录](../../src/lerobot/utils/umi_record.py)，并能在原始目录的父目录创建锁文件、在输出位置写入文件。

<a id="sec-1"></a>

## 1 生成标注

按实际路径修改以下示例。输出应位于原始目录外。新开终端后需重新设置这两个变量。

```bash
# 指定原始记录目录
raw=data/handumi_data/raw/umi_teleop_record_20261215113200
# 指定标注和数据集的存放目录
out=data/handumi_data/umi_teleop_record_20261215113200_split
```

首次生成时，JSON 文件及同名的 `_plots/` 目录都不能已存在。已有旧标注时，改用新文件名（如 `segments_v2.json`）重新检测，后续重绘和转换也要使用新文件名。`--redraw` 不会更新分割点。

```bash
# 自动识别分割点并绘制每个回合的曲线
uv run --extra dataset python scripts/segment_umi_record.py \
  "$raw" \
  --output "$out/segments.json"
```

[标注脚本](../../scripts/segment_umi_record.py) 按以下默认条件确定分割点。

1. 夹爪开度 `state[7]` 连续 3 帧低于 0.8 确认闭合，连续 3 帧达到或超过 0.8 确认张开。切换时间取连续区间的首帧，忽略短暂越界。
2. 在闭合区间内，找出首个连续 5 帧开度均低于 0.8、最大值与最小值之差不超过 0.001 的窗口。窗口首帧为稳定闭合帧，后续再次夹紧不影响判定。
3. 从稳定闭合到重新张开前，取基座系 TCP 高度 `actual_tcp[2]` 首次达到峰值的帧作为分割点。检查抬升、放置下降和松爪后撤离三个阶段的高度变化。自动回位段（`return`）不参与高度判断或分段训练。

<a id="table-1"></a>

表 1 标注脚本参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `source`（位置参数） | 指定原始记录 | 输入目录 | 必填，原始目录或包含 `raw/` 的推理会话目录 |
| `--output` | 指定标注路径 | 输出文件，重绘时为输入文件 | 必填，JSON 路径。图表保存在同级的 `<文件主名>_plots/` |
| `--redraw` | 按已有标注重绘，不改 JSON | 行为控制 | 默认关闭，指定后不重新检测 |
| `--debounce-frames` | 确认开合状态的连续帧数 | 输入值 | 默认 3，正整数，设为 1 关闭防抖 |
| `--stable-frames` | 判断闭合稳定的窗口帧数 | 输入值 | 默认 5，正整数 |
| `--tolerance`、`--stable-tolerance` | 窗口内允许的最大开度极差 | 输入值 | 默认 0.001，范围 [0, 1] |
| `--lift-mm` | 闭合到峰值的最小抬升量 | 输入值 | 默认 10 mm，有限正数 |
| `--descent-mm` | 峰值到松爪的最小下降量 | 输入值 | 默认 10 mm，有限正数 |
| `--retreat-mm` | 松爪后至少要上升的高度 | 输入值 | 默认 10 mm，有限正数 |
| `-h`、`--help` | 显示帮助并退出 | 行为控制 | 默认关闭 |

<a id="sec-2"></a>

## 2 复核与修正

1. 对照 `$out/segments_plots/000000.png` 与原始记录下的 `episodes/000000/right_wrist.avi` 检查第 0 个回合。蓝色为抓取，绿色为放置，灰色尾段不参与训练。物体是否滑落、是否放入指定区域需看视频确认。
2. 在 `$out/segments.json` 中按 `source_episode_index` 找到对应回合。检查 `review` 的 `reason`，例如多次开合、TCP 缺失或升降幅度不足。按下表修改，保留回合顺序、原始编号、采样表摘要和 `auto_split_frame`。

<a id="table-2"></a>

表 2 回合标注可编辑字段

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `status` | 决定是否纳入两段数据集 | 输入兼输出 | 自动通过为 `accepted`，待复核为 `review`，开合不完整为 `rejected`。修正后设为 `manual`，排除时设为 `rejected`。仅纳入 `accepted` 和 `manual` |
| `split_frame` | 抓取结束与放置开始的交接帧 | 输入兼输出 | 默认取自动峰值，未识别时为 `null`。纳入时须填持物阶段的原始帧号 |
| `end_frame` | 放置结束帧，含该帧 | 输入兼输出 | 默认取最后一个 `published` 帧，无回位标记时取末帧。可提前至松爪后完成撤离的帧 |

[帧号从 0 开始](../../src/lerobot/utils/umi_record.py)。人工修正仍须满足张开、闭合、再张开的完整周期。重绘和分段转换沿用标注中保存的防抖帧数，旧标注缺少该字段时按单帧判定。

```bash
# 修改 JSON 后重绘曲线并查看最新回合计数
uv run --extra dataset python scripts/segment_umi_record.py \
  "$raw" \
  --output "$out/segments.json" \
  --redraw
```

`initial_counts` 只记录首次检测结果。确认终端显示至少一个 `accepted` 或 `manual` 回合后再分段转换。

<a id="sec-3"></a>

## 3 转换抓取和放置数据集

两段应使用同一份标注。[转换脚本](../../scripts/convert_umi_record_to_lerobot.py) 不覆盖已有目录，重新转换时请更换 `--output` 路径。

```bash
# 依次生成抓取和放置数据集
for stage in pick place; do
  uv run --extra dataset python scripts/convert_umi_record_to_lerobot.py \
    "$raw" \
    --segments "$out/segments.json" \
    --stage "$stage" \
    --output "$out/lerobot_$stage"
done
```

检查 `$out/lerobot_pick/` 和 `$out/lerobot_place/` 下的 `meta/handumi_convert.json`。两段应对应相同的原始回合，各自独立编号并计算统计量。

<a id="table-3"></a>

表 3 转换脚本参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `source`（位置参数） | 指定原始记录 | 输入目录 | 必填，与[表 1](#table-1) 相同 |
| `--segments` | 指定匹配原始记录的标注 | 输入文件 | 默认未设置。分段时必填 JSON 路径，完整任务须省略 |
| `--stage` | 选择任务 | 行为控制 | 默认 `full`，也可选 `pick` 或 `place` |
| `--output` | 指定新数据集路径 | 输出目录 | 默认在输入目录同级新建 `lerobot_<输入目录名>`，分段时追加 `_pick` 或 `_place` |
| `--eval-split` | 关节统计使用的验证集比例 | 输入值 | 默认 `0.1`，仅剩一个回合时默认 `0`。验证回合不参与状态和动作统计 |
| `--eval-split-strategy` | 选择验证回合 | 输入值 | 默认 `random`，可选 `tail` |
| `--eval-split-seed` | 随机划分种子 | 输入值 | 默认 `1000` |
| `--workers` | 并行处理的回合数 | 输入值 | 正整数。默认取可用 CPU 数与 32 的较小值，实际并行数不超过有效回合数 |
| `--action-source` | 选择下一帧七轴动作来源 | 行为控制 | 默认 `future_state`（实测状态），可选 `command`（下发指令）。夹爪始终用下一帧实测开度 |
| `-h`、`--help` | 显示帮助并退出 | 行为控制 | 默认关闭 |

例如 `split_frame=285`、`end_frame=519` 时，Pick 的观测为第 0～284 帧，动作标签为第 1～285 帧。Place 的观测为第 285～518 帧，动作标签为第 286～519 帧。两段均保留原有的关节表示和基座系 TCP。

<a id="sec-4"></a>

## 4 可选：转换完整任务

沿用第 1 节的路径变量，省略 `--stage` 和 `--segments`。完整任务不读取人工标注，仍过滤开合不完整的回合。默认保留自动回位过程，使用 `--action-source command` 时排除回位段。

```bash
# 生成完整抓取放置数据集
uv run --extra dataset python scripts/convert_umi_record_to_lerobot.py \
  "$raw" \
  --output "$out/lerobot_full"
```

<a id="appendix"></a>

## 附录

<a id="table-index"></a>

### 表格名录

- [表 1 标注脚本参数](#table-1)
- [表 2 回合标注可编辑字段](#table-2)
- [表 3 转换脚本参数](#table-3)
