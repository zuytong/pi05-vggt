# RoboTwin 小步迁移实验

2026-11-21：用户决定暂时结束 LIBERO，迁移 B/C/D 三种训练设置到 RoboTwin。流程采用少量任务先验证，起点使用**官方已适配 RoboTwin 的 π0.5 检查点**。迁移的是训练方法；LIBERO 的动作头配置、归一化与已经训练出的 B/C/D 适配器不直接作为这次的共同起点。

## 当前完整结果

2026-11-26 00:01:59，[修正采样实验](../results/robotwin/spatial_corrected_alignment_v1/修正采样实验结果分析.md)完整结束，`run.exit=0`。修正 C42 为 70/100、C43 为 63/100；合计 66.5%，B 为 64%、旧 C 为 64.5%。200 段新录像与状态轨迹核验通过，去重主评测累计 940 条、140 个不同初态。配对区间仍跨零，尚无稳定总体收益证据。[所有组别最终成功率](../results/robotwin/各组最终成功率汇总_20261126.md) · [本机收集验收](../results/robotwin/spatial_corrected_alignment_v1/final-local-collection-verification.json)

以下保留此前启动和执行记录，最终状态以上文为准。

2026-11-25 17:25:32 启动[修正采样 C42/C43](../results/robotwin/spatial_corrected_alignment_v1/扩展排查与修正实验说明.md)。扩展检查通过，未发现新增学习逻辑错误；独立生成 240 份 `align_corners=False` 教师目标，保持 λ=0.01、原初始化与训练序列，各训练 500 次后用原固定初态新增 200 回合。当前无新成功率结论。[实验规范](corrected-alignment-spec.md) · [启动验收](../results/robotwin/spatial_corrected_alignment_v1/launch-verification.json)

2026-11-25 完成[教师与学生视觉特征坐标审计](../results/robotwin/alignment_coordinate_audit_v1/视觉特征坐标对齐核查.md)：原始图像、相机、token 对应通过；现有教师 `align_corners=True` 造成 37×37→16×16 采样中心不匹配，最大水平偏差约 5.68 个源像素。四个真实样本逐元素复现旧缓存。候选 `False` 对齐名义中心，但尚未训练验证成功率；旧代码和缓存均未覆盖。[验收证据](../results/robotwin/alignment_coordinate_audit_v1/audit-verification.json)

2026-11-25 15:39:34，训练种子 42 的同初态扩大评测完成，`run.exit=0`；B/C（λ=0.01）均为 65/100。与种子 43 合并后，B 为 128/200、C 为 129/200，差 +0.5 个百分点，条件性配对区间 [−4，+5.5]，尚无稳定总体收益。新增 160 回合，历史去重为 740 条、140 个不同初态。两种子 B/C 的 400 条记录仍共享 100 初态。[本轮综合分析](../results/robotwin/spatial_seed42_scale_v1/两训练种子50初态综合分析.md) · [同初态录像](../results/robotwin/spatial_seed42_scale_v1/two-seed-case-tables.md) · [独立分析程序](analyze_two_seed_scale.py)

2026-11-24 21:03:47，训练种子 43 的 λ 补测及每任务 50 初态评测结束，`run.exit=0`。B、C（λ=0.1）、C（λ=0.01）分别为 63%、60%、64%。新 C−B 为 +1 个百分点，配对条件性 95% 区间 [−6，+8]；堆叠 +8、排序 −6，尚无稳定总体收益。四个任务累计 580 条不同条件与初态组合、140 个不同初态，全部独立复算，无技术错误。[本轮完整分析](../results/robotwin/spatial_seed43_scale_v1/种子43扩大样本与lambda对照分析.md) · [同初态录像](../results/robotwin/spatial_seed43_scale_v1/case-tables.md) · [独立复算程序](analyze_seed43_scale.py)

[全部结果索引与成功率表](../results/robotwin/README.md) · [综合分析与下一步建议](../results/robotwin/comparison_20261123/RoboTwin_全部实验对比与下一步建议.md) · [逐例录像入口](../results/robotwin/comparison_20261123/case-tables.md) · [完整复算统计](../results/robotwin/comparison_20261123/analysis.json)

以下保留各轮方案与执行历史；当前是否完成，以本节及各轮最终验收为准。

21:40 完成计算路径与梯度诊断，48 组 B/C0 损失和梯度比较、12 组动作采样均一致。8 个验证锚帧上的 C500 加权对齐梯度与动作梯度范数比中位数分别为 0.836、0.418；夹角多数接近正交、部分略为负相关。实际插值算子确认当前教师到学生网格有最大约 5.68 个源像素的中心偏移，尚未改动缓存。

21:50 完成随后两个 λ=0.01、500 次更新的训练及统一验证。旧 B、旧 C、新 C 共六个检查点均用同一编译函数重评全部 40 个验证锚帧；新 C 比旧 C 的动作验证损失分别低 25.7%、46.7%，比 B 高 5.0%、3.1%。这轮不增加仿真回合，主成功率表不变。两个新检查点已备份到本机 E 盘并逐文件校验。[完整诊断与低权重报告](../results/robotwin/spatial_low_alignment_v1/对齐诊断与低权重验证.md) · [独立复算](../results/robotwin/spatial_low_alignment_v1/independent-verification.json) · [诊断协议](alignment-diagnostics-protocol.json) · [低权重协议](low-alignment-validation-protocol.json)

`spatial_fresh_v1` 已于 **11 月 24 日 01:40:18 完成**，`fresh.exit=0`，100 回合与全部录像、状态轨迹复算通过。A、B42、λ=0.01 的 C42、B43、λ=0.01 的 C43 分别为 60%、55%、65%、75%、70%；C−B 为 +10、−5 个百分点，平均 +2.5，尚无稳定收益。20 个专家可行初态在评测前固定，与旧测试集无重叠；旧 λ=0.1 与新 λ=0.01 之间尚缺同测试集直接比较。已完成结果及空间阶段六个适配器的本机备份，完整基础模型和数据盘继续保留。[本轮分析](../results/robotwin/spatial_fresh_v1/低权重新初态实验分析.md) · [说明](../results/robotwin/spatial_fresh_v1/README.md) · [协议](fresh-spatial-protocol.json) · [启动程序](run_fresh_spatial.sh) · [服务器核验](verify_fresh_spatial.py) · [本机独立复算](analyze_fresh_results.py)

## 比较内容

2026-11-21 已按用户要求在准备完成后启动 `pilot_v1`。官方权重整包与解压文件已校验，实际使用第 29,999 步和 `RoboTwin_lerobot_v30` 归一化资产；120 个样本的归一化动作往返最大误差约 `1.2e-7`。四个核心模型实现文件与官方适配器内版本逐字节一致。[模型配置验收](evidence/model/model-config-verification.json)

原始策略在两任务各 2 个固定初态上完成 4/4，零初始化 LoRA 与原模型输出差异为 0，同一种子重置后的输出完全重复。B/C/D 各 50 次更新均完成，冻结参数、初始化与训练样本顺序的配对检查通过；C/D 的独立对齐梯度分别约为 0.00563、0.00564。[初始策略验收](evidence/pilot_v1/initial-equivalence.json) · [原始策略回合](evidence/pilot_v1/baseline-verification.json) · [训练控制验收](evidence/pilot_v1/training-controls.json)

三组 60 回合于 19:08:49 全部完成并独立复算：双瓶均为 9/10；叠碗 B 为 8/10、C/D 均为 10/10；合计 B **85%**、C **95%**、D **95%**。C/D 只比 B 多完成两个叠碗案例，C/D 的逐例成败完全相同。当前只有一个训练种子，尚未建立稳定收益；A 的 4 回合也不足以判断是否超过原始底座。[完整分析](../results/robotwin/pilot_v1/RoboTwin_首轮实验分析.md) · [独立复算](../results/robotwin/pilot_v1/independent-analysis.json)

用户确认后的 `followup_43_v1` 已于 21:23:45 启动、22:11:50 完成，`followup.exit=0`。保留原 A 的 4 回合并补齐另 16 回合后，A 为 **19/20（95%）**；训练种子 43 的 B/C 各 50 次更新、各 20 回合，结果均为 **19/20（95%）**。数据划分、教师缓存、策略种子 0 与评测初态不变，原 `pilot_v1` 未改写。六种设置的 120 条组合记录均已核对，20 初态的初始 RGB 在所有设置间一致，没有技术错误。[完整后续分析](../results/robotwin/followup_43_v1/RoboTwin_A补测与两训练种子分析.md) · [独立复算](../results/robotwin/followup_43_v1/independent-analysis.json) · [后续固定协议](followup-43-protocol.json)

A、C42、D42、B43、C43 的逐例成败完全相同。上一轮 C 相对 B 的优势未在第二训练种子重复，且未超过原始 A；只有 B42 在叠碗 100004、100009 额外失败。当前更符合缓解某次微调退化的解释，尚不支持稳定提升或新增能力的结论。新运行目录为 `/data/pi_robotwin_vggt/experiments/followup_43_v1`，最终训练与评测控制检查均通过，没有补训 D 或扩展种子。

## 空间任务后续实验

用户同意后，2026-11-21 22:47 已在独立目录 `/data/pi_robotwin_vggt/experiments/spatial_v1` 启动下一轮，后台会话为 `robotwin_spatial`。先用 A 对双瓶 100009 做一次带物体状态记录的诊断重放，不计入主成功率；然后测试预先固定的两个新任务：

| 任务 | 选择原因 | 官方动作上限 |
|---|---|---:|
| `stack_blocks_three` | 三物体相对位置、叠放高度、连续抓放 | 1,200 |
| `blocks_ranking_size` | 随机颜色与尺寸下判断大小、形成正确空间顺序 | 1,200 |

两任务的物体由官方代码直接生成，复用现有机器人资产。每任务从环境种子 200000 起按顺序筛出最先 10 个专家可行初态，固定后测 A，不根据模型成败替换种子。每个动作记录三物体位置、夹爪状态，所有完整回合保留视频。成功判定沿用官方实现。

若任一任务 A 为 0/10，则停止并诊断；若两任务 A 均至少 9/10，则停止并报告改善空间不足。其余情形进入 B/C 对照，仍保留两个任务和全部固定案例。B/C 从同一官方底座分别训练 500 次更新，训练种子 42、43，策略种子 0，各对照组使用配对初始化、样本顺序与动作噪声，只评测预定的第 500 次更新，不按测试成功率挑选检查点。

每任务 20 条训练、10 条验证示范；均匀抽取 100 个训练锚帧和 20 个验证锚帧，合计 240 个三相机教师目标。原有投影、LoRA、对齐层、损失权重和优化器实现不变。新任务、更多锚帧与 500 次更新构成新的实验条件，应在本轮内部比较 B/C，不能把跨轮差异归因于某一个因素。

训练门槛、零成功和接近上限的停止分支，以及第三件物体的初态校验已检查。模型与数据处理的 9 个已有文件在服务器上逐字节比对通过；任务适配及新增诊断记录使用独立快照，旧实验不改写。数据下载在 A 阶段并行进行，教师提取和模型训练按顺序使用 GPU。总运行上限 4 小时，最多 100 个主评测回合加 1 个诊断回合，技术错误即停，不自动增加 D 或搜索超参数。

`status.txt` 记录当前阶段，`spatial.exit` 记录结束码。若基线门槛关闭，以 `baseline-gate.json` 解释停止原因；只有进入训练并通过最终 `comparison.json`，才表示 B/C 全部对照已完成。[固定协议](spatial-v1-protocol.json) · [状态与数据校验](verify_spatial.py)

共同双瓶 A 重放已完成：初始图像及种子与原记录一致，仍在 400 步失败。红瓶相对初始姿态在动作 51 首次转动超过 60°，全程最高功能点 z=0.86356 m，未达到官方 0.89 m 要求；绿瓶最高为 1.02652 m，最终满足该侧目标。关键帧确认红瓶在初次抓取时倾倒，随后没有有效恢复。[诊断、数值与关键帧](../results/robotwin/spatial_v1/共同双瓶失败诊断.md)

示范数据下载在第 22 个成员附近遭遇 `IncompleteRead`，最先 21 条完整文件保留。A 基线继续运行，独立的 `robotwin_spatial_data_retry` 会话使用相同固定划分续传，最多 3 次、每次 20 分钟，复用文件均重新核对 ZIP CRC。接续会话 `robotwin_spatial_resume` 等待原 A 基线结束；只有基线门槛通过、原进程确实停止于数据依赖、下载恢复成功，才继续原定 B/C。不会重跑诊断或 A，也不延长自 22:47 起的 4 小时总上限。原 `spatial.exit` 保留；发生接续时，最终应联合检查 `completion.exit`、`data-recovery.exit` 与 `comparison.json`，不能仅凭原退出码判断最终状态。接续代码及校验清单位于运行目录的 `recovery`，未更改原冻结快照。

ZIP 成员流式读取再次中断后，已停止旧数据重试进程，保留 27 条完整文件，改由 `robotwin_spatial_data_ranges` 使用既有分段下载器以 8 MiB 分块、4 路连接获取两份固定版本完整 ZIP。每份均核对官方 LFS SHA256，再用未修改的数据准备实现从本地 ZIP 读取相同成员和划分。传输方式变化单独记录在 `recovery/transport-recovery.json`，旧重试退出码保存在 `data-recovery-attempts.exit`；新恢复完成后才写入 `data-recovery.exit=0`。完整 ZIP 的核验信息保存在 `data/archive-verification.json`。截至 23:03 已实际完成 12 个分块，A 已完成 5/20 回合，未出现模型评测技术错误。

**用户 23:09 更新安排：A 完成后暂停，B/C 明天再继续。** 已取消排队的 `robotwin_spatial_resume` 及其等待进程，没有任何训练目录或训练启动。`robotwin_spatial_stop_after_A` 在 A 完整结束后校验 20 回合，停止本轮计算与仍在运行的数据下载，保留录像、逐动作记录、完整文件及下载断点。暂停安排保存在 `stop-after-A.request.json`，设置核验在 `stop-after-A.setup-verification.json`，实际停止结果写入 `pause-verification.json`。该用户安排优先于此前自动进入 B/C 的流程；明天收到新的继续指示后才能恢复训练。停止任务不执行服务器关机操作。23:11 核对 A 已完成 11/20，无技术错误，停止守护仍在运行。

**2026-11-23 恢复前复核：** A 在 11 月 21 日已完整结束，三积木堆叠 8/10、大小排序 7/10，总计 15/20。20 个录像和 20 个逐动作状态文件已备份到本机，归档 SHA256 为 `c14d367082bfaae0cd2902a3208cbe593155998ace88d4b5fd64f9d436cf94ba`，90 个归档输入文件逐一核验通过。[本机独立复算](../results/robotwin/spatial_v1/A-local-verification.json)

上段记录的是当时设置的暂停安排，实际停止守护随后因 `A named session is running an unexpected command` 报错，未生成 `pause-verification.json`。因此不能声称该守护已验收成功。本次恢复前重新检查：没有活动实验会话，没有任何 B/C 训练目录；原工作在已知的失败数据依赖处以 `spatial.exit=1` 退出，独立恢复下载最终成功，两份完整 ZIP 和 60 条示范的 SHA256 均通过。失败的守护日志与原退出码继续保留。

收到新的继续指示后，使用独立的 `resume-20261123` 控制目录，只接续样本导出、240 个 VGGT 教师目标、接口与零 LoRA 等价检查，以及原定 B/C 两训练种子的 500 次更新和 80 个新增回合。原冻结 `tools`、A 结果、底座、数据划分、任务和初态均不改写。前两次接续尝试分别暴露教师环境缺少 `h5py` 与官方解码器所需的 `cv2`，均在 B/C 训练之前停止。补齐与现有数据环境相同的 `h5py==3.11.0`、`opencv-python-headless==4.10.0.84` 后，依赖清单确认只增加这两包；两个任务的实际示范均通过三相机解码、与导出 RGB 数组逐像素比对、518 像素教师输入和 576 个有效 patch 检查。失败日志保存在 `resume-20261123/attempt-1`、`attempt-2`，完整修复依据在 `environment-repair.json`。[教师输入验证](verify_teacher_input.py) 同时进入了接续构建的前置核验，防止相同问题再次延迟启动。

18:09 已重启 `robotwin_spatial_resume`，教师特征开始实际生成。21 日原工作耗时 2,454 秒，从原 14,400 秒计算预算中扣除，暂停天数不计；本次最初于 18:02 开始计时，恢复与修复均不延长该窗口，截止约为 11 月 23 日 21:21。出现技术错误或超过时限即停，不自动补 D 或搜索超参数。最终必须同时检查 `resume.exit=0`、`comparison.json`、两个种子的训练控制及 80 个新增完整回合；历史 `spatial.exit=1` 不能代表本次接续结果。[接续构建与前置核验](prepare_spatial_resume.py)

18:14 的启动验收快照记录：240 份教师缓存和 60 条示范校验通过；240 个样本的相机与动作接口检查通过，关节 delta 往返最大绝对误差约 `1.19e-7`；零 LoRA 与原始策略的输出最大绝对差为 0，策略种子重置可复现；B42 当时完成 123/500 次有效更新。[启动验收快照](../results/robotwin/spatial_v1/resume-launch-verification.json)

21:05:29 完整结束。A/B42/C42/B43/C43 合计成功数分别为 15/13/10/15/12，各 20 回合；服务器重新核验 17 个冻结源码、60 个锁定输入和 4 个最终检查点 SHA256，全都通过。两训练种子的 B/C 初始化、样本序列和底座控制通过，C 辅助梯度非零；100 段录像与 100 个逐动作状态文件已全部收集到本机。后台会话退出，GPU 空闲。[最终服务器核验](../results/robotwin/spatial_v1/server-final-verification.json) · [本机收集验收](../results/robotwin/spatial_v1/final-local-collection-verification.json)

服务器运行目录为 `/data/pi_robotwin_vggt/experiments/pilot_v1`。原任务在 19:05:29 触及一小时上限，`pilot.exit=124`，D 已完成 18 回合；保留原权重与已完成记录，仅接续缺失两回合后，`completion.exit=0`，状态为 `complete_after_timeout_resume`。完成必须同时检查最终成功退出记录、`comparison.json` 的训练与评测控制，以及 60 个完整回合的独立复算；原始超时记录保留，不能仅凭它判定最终未完成。

| 组 | 训练内容 | 主比较 |
|---|---|---|
| B | 动作损失，PaliGemma rank-16 LoRA | 继续微调本身的参照 |
| C | 与 B 配对，增加冻结 VGGT 特征监督和投影头 | C−B：VGGT 监督的作用 |
| D | 与 C 配对，教师目标增加二维位置编码 | D−C：额外位置编码的作用 |

所有组共用底座、数据划分、样本顺序、动作噪声、优化器、更新次数、三路有效相机和同一台实例。C/D 投影头初始化也配对。VGGT 只离线生成教师特征，部署时由 π0.5 独立输出动作。

首轮任务选 `pick_dual_bottles`（双瓶搬运）和 `stack_bowls_two`（双碗堆叠）。前者检查双臂抓取与同步，后者检查精细摆放。本轮使用 clean 场景；背景库约 11 GB，clean 场景的桌面与墙面直接用几何体和材质生成，因此不下载随机背景库。[任务实现](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/envs) · [场景实现](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/envs/_base_task.py)

## 数据与模型适配

每任务官方 clean 包有 50 条示范。计划按整条轨迹固定划分 20 条训练、10 条验证、20 条预留。短训每任务先抽 50 个训练锚帧与 10 个验证锚帧。这里的验证划分只针对本次继续训练：官方底座可能已见过这些示范，不能用它声称测试了未见预训练数据的泛化。[数据版本和文件校验值](sources.json) · [官方数据与权重](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186)

已抽查两个任务的第 0 条示范，分别有 124、311 帧。状态与动作向量均为左右臂各 6 个关节加 1 个夹爪，共 14 维。相机固定为头部、左腕、右腕；数据额外保存的第三人称视角不输入策略。图像为 320×240，使用官方 `decode_image_bit` 兼容历史与带标记两种编码，输出直接是 RGB，不再换色。数据中的 `frequency=15` 仅作为原始元数据保留，实际仿真动作计时与执行方式须从评测控制器验证，不能据此推算每回合的真实秒数。[数据抽查记录](evidence/data-probe.json) · [官方解码器](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/data/decode_image_bit.py)

学生侧三路图像产生 768 个视觉 token。教师侧将原图等比例放入黑色方形画布，再缩放至 518×518；这样与学生 224×168 内容加上下各 28 像素黑边保持相同视野。VGGT 的 37×37 网格插值到 16×16，每帧为 `[3,256,2048]`。对齐损失仅使用完全位于图像内容内的 patch，共 576 个；上下黑边不参与 C/D 的对齐平均。D 的 UV 位置目标重复到三路相机，形状 `[1,3,256,2048]`，沿用缩放系数 0.1。[教师检查记录](evidence/teacher/report.json)

动作 horizon 预期为官方 π0.5 默认的 50，内部维度补齐到 32、输出恢复为 14 维。最终须先核对权重形状、资产中的归一化文件、关节 delta 与夹爪约定，不能套用 LIBERO 的 10×7 输出。当前新版默认适配器指向 RoboDojo 的 `arx_x5_sim` 配置，不能把它当作 RoboTwin 权重的归一化配置直接使用。[官方适配器](https://github.com/XPolicyLab/XPolicyLab/tree/fa431ecd893ee706883e64fe5fe1464ec8cd928d/policy/Pi_05)

## 执行顺序与验收

1. 固定源码与数据版本，准备独立的 `/data/pi_robotwin_vggt`；检查渲染、示范字段和三视角教师特征。
2. 下载所选官方 π0.5 压缩包，完成整包 SHA256、完整目录、参数和归一化检查。压缩包开头有 `29999`，最终训练起点以完整目录为准，不假定默认配置中的 `59999` 一定存在。
3. 准备两个任务的精简模型和 ALOHA 机器人资产，验证真实任务初始化、专家可行性与动作执行。
4. 原始策略先各试 2 回合；检查相机对应、动作单位和策略随机数重置。若成功率明显接近上限，先报告，再讨论是否引入随机化环境或更难任务。
5. B/C/D 各验证 1 次更新，检查损失有限、辅助监督能回传到学生 LoRA、冻结参数未变、保存与重载有效。
6. 验收后每组短训到 50 次更新，每任务用同一批 10 个可行初态评测，共 60 回合。训练与评测先设一小时运行上限，超时保留状态，不自动扩量。

每任务 10 回合的变化单位是 10 个百分点，这一轮只验证流程和查找明显退化。判断 VGGT 或 PE 的稳定作用，需要下一轮增加回合和独立训练种子。保存逐回合环境种子、策略种子、成功、动作步数、错误、视频与初始状态校验；不只比较汇总成功率。先用官方专家筛出可行初态并固定名单，再给各组使用，避免三组自行跳过不同种子。[机器可读协议](pilot-protocol.json)

## 当前验证与边界

- SAPIEN 3.0.0b1 在 RTX 5090 上的无界面光栅和光线追踪测试画面已生成，均为 320×240 RGB，红色方块像素和画面变化检查通过。
- 官方示例的 OIDN 后端输出 `unsupported device type: CUDA`，虽然能出图，尚不能认为降噪正常。OptiX 测试可生成画面且没有该错误。本轮拟统一采用 OptiX，保留这个与默认配置的环境差异；它不代表完整官方视觉流水线已复现。[OptiX 测试](evidence/render/optix-report.json)
- VGGT 权重整文件 SHA256 已再次核对；两条三相机样本均输出有限 FP16 特征，教师提取峰值显存约 3,746 MiB。这个数字只覆盖教师提取，不能当作 π0.5 三视角训练的显存占用。
- 两个真实任务均在环境种子 `100000` 下通过三相机、14 维关节状态和保持动作检查；随后官方专家各完成一回合并通过任务成功判定。这只验证场景与规划器，尚非 π0.5 成绩。第一次进程启动含规划预热约 36–50 秒，不用它外推稳定评测速度。
- 两个任务各 20 条训练、10 条验证示范已经准备完成，共 60 条。100 个训练锚帧与 20 个验证锚帧的教师缓存全部生成；独立复核了 60 个 HDF5 的 SHA256、训练验证无轨迹重叠、帧号范围和 120 个教师文件校验值，均通过。[独立复核](evidence/data/independent-verification.json) · [教师缓存检查](evidence/data/teacher-verification.json)
- 首条示范与精简资产采用固定版本的 HTTPS 分段读取，核对 ZIP 成员 CRC 并记录解出文件 SHA256；没有下载整个 ZIP 时，不声称已经核验整包 LFS SHA256。
- 原始策略闭环、动作适配、首轮 60 回合，以及后续 56 个新增回合均已验收。A 补测与种子 43 的 B/C 复测已经完成，全部原始记录与录像已收集到本机；完整模型权重不在本次结果归档范围内。下一轮建议先诊断共同双瓶失败，并在固定的更丰富任务或初态上核对原始底座，再开展等预算的 B/C 训练对照。

## 准备脚本与状态查看

这些脚本用于本次现有服务器，依赖 `/data/pi_libero/tools/uv`、已有 VGGT 源码/权重和本机 SSH 代理。数据与新环境写入 `/data/pi_robotwin_vggt`；仿真环境通过 `.pth` 只读复用已有 CUDA PyTorch，其他仿真依赖单独安装。重新迁移到空服务器时需先恢复这些前提，不是任意主机通用的一键安装器。

```bash
bash tools/checkout_sources.sh
bash tools/bootstrap_probe.sh
bash tools/bootstrap_sim.sh
source tools/runtime_env.sh
.venv-probe/bin/python tools/configure_sim.py --robotwin sources/RoboTwin --output results
```

`configure_sim.py` 记录单处 OIDN→OptiX 差异，并调用官方脚本从机器人模板生成本机 `curobo_left.yml`、`curobo_right.yml`。该步骤在资产准备后执行。当前 `pytorch3d` 未安装；所选 RGB 任务的实际初始化、动作与专家检查已通过，点云流程没有验收。

官方权重准备在 `robotwin_weights` 会话中运行，最多两小时，结束后写入 `results/checkpoint-download.exit`。日志中的开始标记不表示权重校验完成。成功时还必须存在 `results/checkpoint-inventory.json`，其中 `status` 为 `verified`。

本机代理不能稳定承受新版 Xet 的高并发连接，因此当前采用 4 路直接 HTTP 分段传输，每完成 64 MiB 保存一条续传记录；到达时限后仍能保留完整分段。中断重试、已完成分段跳过和错误 Range 拒绝均用本地小文件服务检查通过，并用官方 LFS SHA256 做最终整包校验。下载环境独立于策略和教师环境；首次准备需要用已有 `uv` 创建 `.venv-download` 并安装 `tools/download-requirements.txt`。权重只有在整包校验成功后才移动到正式文件名，脚本随后读取完整目录与小型归一化资产。旧下载器的临时失败文件已回收，诊断日志保留。下载需保持本机 VPN 和 SSH 代理通道在线。

```bash
tmux ls
tail -n 15 /data/pi_robotwin_vggt/logs/checkpoint_download.log
cat /data/pi_robotwin_vggt/results/checkpoint-download.exit
```

单个选定推理检查点的解压上限为 20 GiB，另留 4 GiB 余量；下载完成先清点完整目录，只解压所选权重与归一化资产，不解压不需要的训练状态。若超限则先处理空间，不覆盖已有实验。

RoboTwin 固定为 `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`，XPolicyLab 使用其固定子模块 `fa431ecd893ee706883e64fe5fe1464ec8cd928d`，不运行会自动升级子模块的全量安装器。运动规划器使用官方安装脚本指定的 cuRobo v0.7.8，对应 `d64c4b005459db10c5dd867d8b30a87d5bda9bdb`。源码、数据、模型仍适用各自上游许可；本仓库不重新分发完整权重与数据包。
