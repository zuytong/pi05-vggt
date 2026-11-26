# 结果记录与完整录像

仓库保存实验代码、逐回合成功记录、状态轨迹、图表、关键帧及验收材料。完整仿真录像由私有 [2026-11-26 实验 Release](https://github.com/zuytong/pi05-vggt/releases/tag/experiments-20261126) 提供，读取需要有该私有仓库的权限。

视频包按内容哈希保存每段视频一次，清单记录它在项目中的全部引用路径。恢复后，逐例表中的相对视频链接可在本地使用；GitHub 网页阅读时，请通过 Release 下载完整录像。

本次包覆盖 1667 个视频引用路径、1528 份不同视频内容，包含复用记录、诊断片段和 LIBERO 样例。视频文件数不作为独立测试回合数；RoboTwin 主结果按去重的 940 条条件记录和 140 个初态统计。

## 下载与恢复

在克隆后的项目目录运行以下命令。下载目录应位于空间充足的磁盘，例如本机 E 盘；恢复程序只需要 Python 标准库。

```bash
gh release download experiments-20261126 --repo zuytong/pi05-vggt \
  --pattern simulation-videos_20261126.zip --dir downloads
python tools/restore_videos.py --archive downloads/simulation-videos_20261126.zip --verify-only
python tools/restore_videos.py --archive downloads/simulation-videos_20261126.zip
```

`--verify-only` 核对整包与每段视频的 SHA256，不写入视频。恢复时保留内容相同的已有文件；遇到不同内容的已有文件即停止，不覆盖。程序拒绝越过项目目录的目标路径。

[视频路径与校验清单](video-index.json) 记录包名、大小、SHA256 和每个引用路径。该包包含本项目截至本次同步的仿真录像及上游许可说明，不包含模型权重、教师特征缓存、Python 环境或原始示范数据。

## 当前分析入口

- [RoboTwin 全组成功率](../results/robotwin/各组最终成功率汇总_20261126.md)
- [修正采样实验分析](../results/robotwin/spatial_corrected_alignment_v1/修正采样实验结果分析.md)
- [七组同初态视频表](../results/robotwin/spatial_corrected_alignment_v1/corrected-case-tables.md)
- [LIBERO 两训练种子 B/C/D 对比](../results/long/bcd_training_seeds/BCD_training_seed_analysis.md)

运行与复算脚本使用所记录的固定环境和数据路径；下载录像不会安装训练环境或触发服务器实验。上游条款见 [来源说明](../THIRD_PARTY_NOTICES.md)。
