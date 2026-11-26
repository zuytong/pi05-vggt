# LIBERO-Long：B/D 独立训练种子 43 复核

2026-11-18T23:14:44.842711+08:00

本轮完成 B、D 各 1,000 回合。B 成功 947 次，D 成功 943 次。**D−B 为 -0.4 个百分点，配对 95% 区间 [-2.2，+1.4]。**

| 训练种子 | 策略种子 | B 成功 | D 成功 | D−B（百分点） |
|---|---|---:|---:|---:|
| 42 | 0 | 470/500 | 475/500 | +1.0 |
| 42 | 1 | 468/500 | 478/500 | +2.0 |
| 43 | 0 | 473/500 | 474/500 | +0.2 |
| 43 | 1 | 474/500 | 469/500 | -1.0 |

训练种子 42 的 D−B 为 +1.5 个百分点，区间 [+0.1，+2.9]。这里按训练种子分别展示；两个训练种子仍不足以充分估计训练随机性。B/D 比较衡量整套 VGGT+PE 方法，位置编码的独立贡献需要同训练种子的 C/D 对照。

是否继续补 C，先看本轮两个策略种子是否都正向、汇总区间下界是否高于 0，再与训练种子 42 的方向及任务表现共同判断。临界变化或方向相反时先审阅原因。

## 逐任务结果

| 任务 | B seed 0 | D seed 0 | B seed 1 | D seed 1 | 净成功数变化 |
|---|---:|---:|---:|---:|---:|
| 00 - put both the alphabet soup and the tomato sauce in the basket | 47 | 49 | 48 | 47 | +1 |
| 01 - put both the cream cheese box and the butter in the basket | 50 | 50 | 50 | 50 | +0 |
| 02 - turn on the stove and put the moka pot on it | 50 | 50 | 50 | 48 | -2 |
| 03 - put the black bowl in the bottom drawer of the cabinet and close it | 50 | 46 | 50 | 49 | -5 |
| 04 - put the white mug on the left plate and put the yellow and white mug on the right plate | 49 | 47 | 48 | 47 | -3 |
| 05 - pick up the book and place it in the back compartment of the caddy | 50 | 49 | 49 | 49 | -1 |
| 06 - put the white mug on the plate and put the chocolate pudding to the right of the plate | 47 | 48 | 46 | 46 | +1 |
| 07 - put both the alphabet soup and the cream cheese box in the basket | 49 | 48 | 49 | 50 | +0 |
| 08 - put both moka pots on the stove | 35 | 39 | 36 | 37 | +5 |
| 09 - put the yellow and white mug in the microwave and close it | 46 | 48 | 48 | 46 | +0 |

## 核对与下一步

B、D 均从原始 pi05_libero 重新训练 1,000 步，训练种子 43 同时控制 LoRA 初始化、样本排列及动作噪声；两组初始 LoRA、样本顺序与数据清单一致。沿用此前超参数、VGGT 缓存及比例 0.1 的教师位置编码。两组推理仍使用同一批 500 个初态和策略种子 0、1。

训练核对、锁定权重校验、2,000 段录像目录及本地独立复算均通过。配对区间按任务内初态重采样，并把同一初态的两个策略种子保留在一起。

[逐回合配对统计](bd-two-seed-comparison.json) · [训练核对](paired-training-verification.json) · [备份与复算核验](collection-verification.json)

本轮只执行 B/D。C 组的补测由用户与助手审阅本报告后决定，收集程序不会自动启动新实验。
