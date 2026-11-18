# π0.5 + VGGT

三组使用同一个已适配 LIBERO 的 π0.5 检查点。A 直接推理，B 继续做动作 LoRA 微调，C 在相同设置下增加冻结 VGGT 的视觉特征对齐。VGGT 在训练前离线提取特征，仿真评测由 π0.5 独立执行。对齐层为 Gemma 第 14 个 block，损失权重 λ=0.1，LoRA rank 为 16。实验参考 Spatial Forcing 的中间特征监督思路。[实验方案](docs/experiment-plan.md) · [Spatial Forcing](https://arxiv.org/abs/2510.12276) · [VGGT](https://github.com/facebookresearch/vggt)

| 评测 | A 原始策略 | B 动作 LoRA | C 动作 LoRA + VGGT | C−B |
|---|---:|---:|---:|---:|
| Goal，策略 seed 0 | 492/500 | 494/500 | 492/500 | −0.4 个百分点 |
| Long，策略 seed 0 | 468/500 | 470/500 | 480/500 | +2.0 个百分点 |
| Long，策略 seed 1 | — | 468/500 | 467/500 | −0.2 个百分点 |
| Long，两种子汇总 | — | 938/1,000 | 947/1,000 | +0.9 个百分点 |

Long 汇总的初态配对 95% 区间为 [−0.8，+2.6] 个百分点。同一训练权重在 500 个固定初态上使用两个策略采样种子，仍需独立训练验证稳定性。[Goal 三组报告](results/formal/LIBERO-Goal_首轮实验汇报.md) · [Long 首轮报告](results/long/formal/LIBERO-Long_首轮实验汇报.md) · [Long 复测报告](results/long/seed1/LIBERO-Long_两种子复测汇报.md)

## 检查记录

逐回合日志包含任务编号、固定初态、环境种子、逐回合策略种子、步数和成功标记。正式组还包含训练日志与配对比较 JSON。报告链接指向关键翻转案例录像。完整录像、模型、示范与特征缓存保留在离线备份。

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
```

正式评测每项 50 个固定初态，环境 seed 7，每执行 5 步重新规划。Long 回合上限 520 步，Goal 为 300 步，两者都有额外 10 步环境稳定期。结果包含配对成功翻转和任务内重采样区间。
