# π0.5 + VGGT

[实验结果与完整录像下载](docs/artifacts.md) · [RoboTwin 全组成功率](results/robotwin/各组最终成功率汇总_20261126.md)。完整录像保存在私有 Release，恢复后可在本地打开逐例视频表。

各组使用同一个已适配 LIBERO 的 π0.5 检查点。A 直接推理，B 继续做动作 LoRA 微调，C 在相同设置下增加冻结 VGGT 的视觉特征对齐，D 再给教师目标增加二维位置编码。VGGT 在训练前离线提取特征，仿真评测由 π0.5 独立执行。对齐层为 Gemma 第 14 个 block，损失权重 λ=0.1，LoRA rank 为 16。实验参考 Spatial Forcing 的中间特征监督思路。[实验方案](docs/experiment-plan.md) · [Spatial Forcing](https://arxiv.org/abs/2510.12276) · [VGGT](https://github.com/facebookresearch/vggt)

| 评测 | A 原始策略 | B 动作 LoRA | C 动作 LoRA + VGGT | C−B |
|---|---:|---:|---:|---:|
| Goal，策略 seed 0 | 492/500 | 494/500 | 492/500 | −0.4 个百分点 |
| Long，训练 seed 42、策略 seed 0 | 468/500 | 470/500 | 480/500 | +2.0 个百分点 |
| Long，训练 seed 42、策略 seed 1 | — | 468/500 | 467/500 | −0.2 个百分点 |
| Long，训练 seed 42、两策略种子汇总 | — | 938/1,000 | 947/1,000 | +0.9 个百分点 |

Long 汇总的初态配对 95% 区间为 [−0.8，+2.6] 个百分点。同一训练权重在 500 个固定初态上使用两个策略采样种子，仍需独立训练验证稳定性。[Goal 三组报告](results/formal/LIBERO-Goal_首轮实验汇报.md) · [Long 首轮报告](results/long/formal/LIBERO-Long_首轮实验汇报.md) · [Long 复测报告](results/long/seed1/LIBERO-Long_两种子复测汇报.md)

2026-11-18 已完成 Long **D 组：C 的教师目标增加二维位置编码**，重新训练 1,000 步后分别评测策略种子 0、1，各完成 500 回合。D 的成功数为 475、478，合计 **953/1,000（95.3%）**。D−C 为 +0.6 个百分点，配对 95% 区间 [−0.7，+1.9]；D−B 为 +1.5 个百分点，补充比较的配对区间 [+0.1，+2.9]，尚需独立训练验证。已有 B/C 录像诊断覆盖 64 个失败回合和七对配对案例，另检查八对 C/D 案例。[D 组结果解读](results/long/position/LIBERO-Long_位置编码结果解读.md) · [现有录像诊断](results/long/video_diagnosis/现有录像诊断.md) · [D 组协议](docs/experiment-plan.md#9-long-d-组额外教师位置编码)

2026-11-21已补齐**训练种子43的B/C/D对照**：B **947/1,000（94.7%）**，C **947/1,000（94.7%）**，D **943/1,000（94.3%）**。C−B为0.0个百分点，初态配对区间[−1.7,+1.7]；D−C为−0.4，区间[−1.7,+0.9]；D−B为−0.4，区间[−2.2,+1.4]。额外教师PE的总体正向收益未稳定复现。C在恢复后的实例评测，按用户选择复用迁移前的B/D完整成绩，跨实例边界随结果保留。

两次训练、两个策略种子的**6,000条原始回合已重新核对与复算**。完整成功率表、每任务对照和组件收益拆分见[两训练种子综合分析](results/long/bcd_training_seeds/BCD_training_seed_analysis.md)，原始统计见[analysis.json](results/long/bcd_training_seeds/analysis.json)。C43权重与1,000段录像已完成增量备份与校验。[C43补测报告](results/long/train43_c/C43位置编码补测报告.md) · [C43收集验收](results/long/train43_c/collection-verification.json) · [先前B/D结果](results/long/train43_bd/BD复核结果解读与明日计划.md)

## RoboTwin 迁移

**2026-11-26 修正采样实验已完成：** C42 为 70%、C43 为 63%，合计 **133/200（66.5%）**；同初态 B 为 64%、旧同 λ C 为 64.5%。相对 B 的 +2.5 个百分点配对区间为 [−3.5，+8.5]，尚无稳定总体收益证据。新增 200 段录像与状态轨迹均已备份核验，全阶段去重共 940 条主评测记录、140 个不同初态。[所有组别最终成功率](results/robotwin/各组最终成功率汇总_20261126.md) · [本轮分析与视频](results/robotwin/spatial_corrected_alignment_v1/修正采样实验结果分析.md)

以下为此前实验的执行与结果历史，当前完整状态以上述最终汇总为准。

2026-11-25 17:25:32 已在扩展核查通过后启动[修正教师采样的 C42/C43 实验](results/robotwin/spatial_corrected_alignment_v1/扩展排查与修正实验说明.md)。240 个样本的动作与训练/部署预处理、两个种子的实际损失、梯度、冻结参数和保存重载均通过检查。新缓存改用 `align_corners=False`，其余学习设置保持原 λ=0.01、各 500 次更新；将沿用原固定初态新增 200 回合，当前尚无新成功率。

2026-11-25 的[视觉特征坐标核查](results/robotwin/alignment_coordinate_audit_v1/视觉特征坐标对齐核查.md)确认：当前教师网格缩放与学生 patch 中心不匹配，最大水平偏差约 5.68 个源像素。720 张原始图像核对通过，四个真实教师样本精确复现旧缓存。原训练代码与缓存未改动，以下成功率仍对应原采样配置；候选修正的闭环效果尚待验证。

截至 2026-11-25，已完成 4 个任务、140 个不同初态、740 条不同模型条件与初态的组合记录，全部独立复算通过。共同起点为官方 RoboTwin π0.5 第 29,999 步检查点，策略种子为 0。下表保留前两阶段 λ=0.1 的成绩，后续新初态及扩大样本结果见下文。

| 设置 | 双瓶与双碗，50 次更新 | 三积木与大小排序，500 次更新 |
|---|---:|---:|
| A | 19/20，95% | 15/20，75% |
| B42 | 17/20，85% | 13/20，65% |
| C42 | 19/20，95% | 10/20，50% |
| D42 | 19/20，95% | 未测 |
| B43 | 19/20，95% | 15/20，75% |
| C43 | 19/20，95% | 12/20，60% |

旧任务 C42 的两个增益案例 A 本来就能完成，C43 与 B43/A 同分。新空间任务中，两个训练种子的 C 都比对应 B 净少 3 个成功回合，均低 15 个百分点；B/C 的描述性种子均值为 70%/55%。当前 C 配置没有形成稳定正向收益。两个阶段任务和预算不同，分别比较；A 每阶段只统计一次，D 未扩展到种子 43 或空间任务。

空间任务于 21:05:29 完成，`resume.exit=0`；100 个完整回合、冻结输入与最终权重校验通过。全部主评测没有技术错误。两种子 C 的对齐损失下降，但动作验证损失分别比 B 高 36.7%、84.7%；下一步优先核对计算路径等价性和辅助目标对动作梯度的影响。

[全部结果索引](results/robotwin/README.md) · [完整分析与下一步建议](results/robotwin/comparison_20261123/RoboTwin_全部实验对比与下一步建议.md) · [逐例录像表](results/robotwin/comparison_20261123/case-tables.md) · [各任务对比图](results/robotwin/comparison_20261123/success-rates.png) · [实验与历史执行说明](robotwin/README.md)

11 月 23 日 21:50 完成后续离线诊断与单因素低权重验证：48 组 B/C0 的动作损失与梯度对照、12 组动作采样均一致；两个 λ=0.01 模型各完成 500 次更新。六个检查点经同一程序重评后，新 C 相对原 C 的动作验证损失降低 25.7%、46.7%，与 B 的差距缩小到 5.0%、3.1%。两个新权重已备份至本机并校验。[诊断与低权重验证](results/robotwin/spatial_low_alignment_v1/对齐诊断与低权重验证.md)

新初态的 100 回合闭环对照已于 **11 月 24 日 01:40:18 完成**，无技术错误。A 为 **12/20（60%）**；B42/C42 为 **55%/65%**，B43/C43 为 **75%/70%**，C 使用 λ=0.01。C−B 两训练种子为 +10、−5 个百分点，描述性均值为 +2.5，条件性配对区间 [−10.0，+17.5]，尚无稳定收益。三积木 B/C 成败相同，变化均来自大小排序。20 个初态在评测前冻结，与旧测试集无重叠，不能用两轮成绩变化单独归因于 λ。[本轮分析与失败原因](results/robotwin/spatial_fresh_v1/低权重新初态实验分析.md) · [逐例录像](results/robotwin/spatial_fresh_v1/case-tables.md) · [成功率图](results/robotwin/spatial_fresh_v1/success-rates.png)

**训练种子 43 的同初态 λ 对照与每任务 50 初态评测于 21:03:47 完成。** B、旧 C（λ=0.1）、新 C（λ=0.01）分别为 **63/100、60/100、64/100**。新 C−B 为 +1 个百分点，配对 95% 区间 [−6，+8]；堆叠为 +8、排序为 −6，尚无稳定总体收益。三组共享 100 个初态，共 300 条记录，其中 40 条复用，新增 260 条。原 20 初态的旧 λ 补测为 65%，与 B 的 75%、新 C 的 70% 可直接配对。全部视频与逐动作轨迹已收回本机并校验。[完整分析](results/robotwin/spatial_seed43_scale_v1/种子43扩大样本与lambda对照分析.md) · [逐例录像](results/robotwin/spatial_seed43_scale_v1/case-tables.md) · [对比图与区间](results/robotwin/spatial_seed43_scale_v1/success-rates-and-uncertainty.png)

**训练种子 42 的同初态扩大评测于 11 月 25 日 15:39:34 完成。** B/C（λ=0.01）均为 **65/100**。两种子汇总为 B **128/200（64%）**、C **129/200（64.5%）**，配对条件性区间 [−4，+5.5]；追加的 80 初态部分两者均为 102/160。堆叠两个种子的净变化均为正、排序均为负，但所有任务层区间也跨零。400 条 B/C 记录共享 100 个初态，当前没有稳定总体提升证据。[两种子综合分析](results/robotwin/spatial_seed42_scale_v1/两训练种子50初态综合分析.md) · [四组同初态录像](results/robotwin/spatial_seed42_scale_v1/two-seed-case-tables.md) · [成功率与不确定性图](results/robotwin/spatial_seed42_scale_v1/two-seed-success-rates.png)

## 检查记录

逐回合日志包含任务编号、固定初态、环境种子、逐回合策略种子、步数和成功标记。正式组还包含训练日志与配对比较 JSON。报告链接指向关键翻转案例录像。LIBERO 的完整录像、模型、示范与特征缓存保留在离线备份；RoboTwin 的全部主评测记录、录像和训练日志已收集到本机。空间阶段 B42/B43、原 C42/C43 与低权重 C42/C43 的六个适配器也已备份到 E 盘并校验；完整基础模型、示范与特征缓存仍保留在服务器。

在本目录用 Python 标准库复算 Long 复测的单种子对照：

```bash
python compare_goal.py results/long/seed1/B results/long/seed1/C seed1-check.json
```

两种子汇总脚本以服务器的运行目录为输入。该目录中的 `eval-formal-B`、`eval-formal-C`、`eval-seed1-B` 和 `eval-seed1-C` 各包含一份 `episodes.jsonl`，分别对应仓库中 `results/long/formal/{B,C}` 和 `results/long/seed1/{B,C}`。

## 在 Linux 服务器重新运行

1. 按本仓库的[复现指南](docs/reproduction.md)准备 Ubuntu 22.04、EGL、OpenPI 和 LIBERO。实验使用 `/data/pi_libero/openpi/.venv` 和 `/data/pi_libero/libero-venv`，从 `$HOME/pi_libero_env.sh` 加载工作目录与运行时配置。OpenPI 固定为 `215abfb217dbac7d5f1273282331b9b1866c0479`，基线检查点位于 `/data/pi_libero/models/openpi-assets/checkpoints/pi05_libero`。
2. 在 `/data/pi_vggt_sf/sources/vggt` 准备 VGGT 源码，实验版本为 `a288dd0`。下载公开的 VGGT-1B Safetensors 到 `/data/pi_vggt_sf/weights/vggt-1b.safetensors`，SHA-256 为 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`。从本目录运行 `bash environment/prepare_pi_vggt_env.sh` 准备独立教师环境。[VGGT-1B 权重](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9)
3. 将本目录的 Python 和 Shell 脚本复制到 `/data/pi_vggt_sf/experiments/long_v1`。在该目录创建 `data` 和 `logs`，把 [LIBERO 示范目录](https://huggingface.co/datasets/physical-intelligence/libero/raw/main/meta/episodes.jsonl)保存为 `data/episodes.jsonl`。本轮目录文件的 SHA-256 为 `0479a2ced6117700e4638a1da54dccd9f60ae5f47485ea6d91390c869befcf08`。示范 Parquet 文件版本固定为 `20f6ab3`。

```bash
set -e
source "$HOME/pi_libero_env.sh"
python3 overlay.py /data/pi_libero/openpi overlay
/data/pi_libero/libero-venv/bin/python select_goal_data.py data --suite libero_10
printf '0\n' > logs/formal-data.exit

bash run_goal.sh long-pilot libero_10
printf '0\n' > logs/pilot.exit
bash run_goal.sh cache libero_10
printf '0\n' > logs/formal-cache.exit
bash run_goal.sh formal libero_10
printf '0\n' > logs/formal.exit
```

上述命令应在有 `set -e` 的 Bash 脚本中顺序执行，退出码记录以各命令成功为前提。为已完成的 Long 检查点补跑策略种子 1：

```bash
sha256sum formal-{B,C}/adapters_1000.npz > logs/retest-seed1-weights.sha256
bash run_goal.sh long-retest libero_10
printf '0\n' > logs/retest-seed1.exit
```

完成 Long 两种子 C 组后，可从同一原始检查点训练 D 并评测两个策略种子。需要固定版本 Spatial Forcing 源码 `/data/pi_vggt_sf/sources/spatial-forcing/openvla-SF/prismatic/util/pooling_utils.py`，用于核对教师位置编码。保留各阶段退出记录；上述 `set -e` 约束同样适用。

```bash
bash run_goal.sh long-position libero_10
printf '0\n' > logs/position.exit
```

Windows 本地可以运行 `python collect_position_results.py --wait`，等待已启动的服务器实验结束，校验原 C 权重、下载 D 组增量备份、核对 1,000 段录像目录，并独立复算 C/D 两种子统计。它只收集当前实验，不启动新训练。结果写入 `results/long/position`，完整新权重和录像写入项目外的 `VGGT_Backup_20261118_position_D`。

正式评测每项 50 个固定初态，环境 seed 7，每执行 5 步重新规划。Long 回合上限 520 步，Goal 为 300 步，两者都有额外 10 步环境稳定期。结果包含配对成功翻转和任务内重采样区间。
