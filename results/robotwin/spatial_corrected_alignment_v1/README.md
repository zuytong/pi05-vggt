# 扩展排查与修正教师采样

**本轮已于 2026-11-26 00:01:59 完整结束，`run.exit=0`。** 两个种子各 100 回合，无技术错误；修正 C 共 133/200（66.5%），B 为 64%、旧 C 为 64.5%，配对区间跨零。200 段录像与状态轨迹均已收回并校验。

[最终结果分析](修正采样实验结果分析.md) · [全部组别成功率](../各组最终成功率汇总_20261126.md) · [配对图表](corrected-success-rates.png) · [七组逐例录像](corrected-case-tables.md) · [独立复算](corrected-analysis.json) · [服务端最终验收](server-final-independent-verification.json) · [本机收集验收](final-local-collection-verification.json)

以下保留启动时的说明与阶段快照，最终状态以上文及验收文件为准。

2026-11-25 17:25:32 启动，当前为运行中的实验；此说明不代表闭环评测已完成。

17:34:55，C42/C43 两份 500 次训练与统一离线验证均已完成并通过验收，进入同初态闭环评测。新 C 的离线动作损失与旧 C 接近，尚无新成功率结论。

[完整排查结果与实验说明](扩展排查与修正实验说明.md) · [启动验收](launch-verification.json) · [固定方案](protocol.json) · [代码与验收规范](../../../robotwin/corrected-alignment-spec.md)

两种子的主要实现检查通过。新教师缓存使用 `align_corners=False`；λ=0.01、初始化、样本序列、优化器与各 500 次更新保持一致。两份新 C 将复用原每任务 50 个初态，共新增 200 回合，与对应旧 B、旧 C 配对比较。

| 证据 | 检查范围 |
|---|---|
| [原始样本](audit/raw-controls.json) | 60 条原始轨迹、240 份样本与动作时序 |
| [预处理](audit/preprocessing-controls.json) | 全部样本的训练/部署输入与动作归一化 |
| [模型种子 42](audit/gpu-controls-seed42.json)、[模型种子 43](audit/gpu-controls-seed43.json) | 实际损失、mask、梯度、目标隔离、初始化、冻结与保存重载 |
| [缓存保护](audit/cache-guard-controls.json) | 正确缓存接受；旧采样和错误校验值拒绝 |
| [初始 RGB 保护](audit/rgb-guard-controls.json) | 实际拒绝分支的正反例检查 |

服务器路径为 `/home/ubuntu/robotwin_evaluations/spatial_corrected_alignment_v1`，后台会话 `robotwin_corrected_alignment`。完成需联合核对最终退出码、训练和评测验收以及对比报告。此处只有已收集的证据副本；运行中新增结果需要后续收集。
