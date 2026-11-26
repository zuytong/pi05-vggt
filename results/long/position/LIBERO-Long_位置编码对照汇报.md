# LIBERO-Long：D 组位置编码对照

2026-11-18T16:34:04.962554+08:00

**两种子汇总：C 947/1,000（94.7%），D 953/1,000（95.3%）。D−C 为 +0.6 个百分点，初态配对 95% 区间 [-0.7，+1.9]。**

本次配对的汇总区间包含 0，当前数据还不能确认位置编码带来稳定的提升。下一步可结合每个种子和失败翻转讨论是否值得追加实验。

| 策略种子 | C 成功 | D 成功 | D−C（百分点） | C 失败→D 成功 | C 成功→D 失败 | 配对 95% 区间 |
|---|---:|---:|---:|---:|---:|---|
| 0 | 480/500 | 475/500 | -1.0 | 8 | 13 | [-2.8，+0.8] |
| 1 | 467/500 | 478/500 | +2.2 | 21 | 10 | [+0.0，+4.4] |

## 每项任务

| 任务 | C seed 0 | D seed 0 | C seed 1 | D seed 1 | 合计净成功数变化 |
|---|---:|---:|---:|---:|---:|
| 00 · put both the alphabet soup and the tomato sauce in the basket | 50 | 49 | 49 | 48 | -2 |
| 01 · put both the cream cheese box and the butter in the basket | 50 | 50 | 50 | 50 | +0 |
| 02 · turn on the stove and put the moka pot on it | 48 | 49 | 47 | 49 | +3 |
| 03 · put the black bowl in the bottom drawer of the cabinet and close it | 48 | 50 | 48 | 49 | +3 |
| 04 · put the white mug on the left plate and put the yellow and white mug on the right plate | 48 | 47 | 48 | 47 | -2 |
| 05 · pick up the book and place it in the back compartment of the caddy | 50 | 49 | 50 | 50 | -1 |
| 06 · put the white mug on the plate and put the chocolate pudding to the right of the plate | 48 | 48 | 46 | 49 | +3 |
| 07 · put both the alphabet soup and the cream cheese box in the basket | 50 | 50 | 50 | 49 | -1 |
| 08 · put both moka pots on the stove | 39 | 38 | 36 | 39 | +2 |
| 09 · put the yellow and white mug in the microwave and close it | 49 | 45 | 43 | 48 | +1 |

## 核对与适用范围

D 从与 C 相同的原始 pi05_libero 重新训练。训练种子 42、1,000 步、训练样本与顺序、LoRA 初始化、动作噪声、优化器、rank 16、Gemma 第 14 个 block 和 λ=0.1 均沿用 C。新增项为教师特征上的二维正余弦位置编码，比例 0.1；与固定作者实现逐元素核对的最大差异为 0。位置表不会在推理时额外运行 VGGT。

两个策略种子各覆盖全部 500 个相同初态，环境种子、逐回合策略种子及任务文本已逐条核对。汇总区间在任务内按初态重采样，同一初态的两个策略种子始终保留为一组。两次策略采样复测不等于两次独立训练。结果也不直接证明三维几何或历史记忆能力发生变化。

训练日志、位置编码记录、逐回合数据、服务器退出码和本地独立复算结果均已保存。[两种子配对统计](position-two-seed-comparison.json) · [收集校验记录](collection-verification.json) · [训练配对核对](training/paired-training-verification.json) · [现有 B/C 录像诊断](../video_diagnosis/现有录像诊断.md)

后续实验由用户与助手共同审阅后决定。本轮没有额外启动其他训练种子、参数搜索或 RoboTwin 实验。
