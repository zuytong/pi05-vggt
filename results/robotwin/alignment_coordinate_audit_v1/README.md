# 视觉特征坐标审计

2026-11-25 完成。当前教师 `align_corners=True` 导致 37×37→16×16 的名义 patch 中心不匹配；未改动训练代码或旧缓存，未启动训练或策略评测。

[完整核查报告与下一轮建议](视觉特征坐标对齐核查.md) · [图示](coordinate-audit.png) · [总验收](audit-verification.json)

| 证据 | 范围 |
|---|---|
| [input-audit.json](input-audit.json) | 全部 240 个锚帧、720 张相机图像逐像素核对；240 份教师缓存校验 |
| [student-audit.json](student-audit.json) | 实际 PIL 图像变换、相机对应、前缀布局与捕获层 |
| [teacher-audit.json](teacher-audit.json) | 采样中心偏差、有效区域与边界 patch 支撑 |
| [feature-audit.json](feature-audit.json) | 四次真实冻结 VGGT 前向；旧缓存精确复现与替代采样差异 |
| [sources](sources/) | 检查过的 18 份实际源码快照 |
| [initial-probe](initial-probe/) | 最初错误选用 JAX 缩放期望值的审计探针及历史日志；已改用实际 PIL 路径重跑 |

服务端证据归档与本机备份收据见 `E:\AAAwork\PI_study\RoboTwin_Coordinate_Audit_Backup_20261125`。本目录的源码快照用于核对历史行为；运行入口为仓库 `robotwin/audit_visual_coordinates.py`，不应修改快照后当作新的训练实现。
