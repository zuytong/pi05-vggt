# 从环境准备到重新运行

本指南使用固定 OpenPI 版本和已完成实验的双 Python 环境路线。所有 Bash 命令在 Linux GPU 服务器执行。Windows 本机负责 SSH 和阅读结果，不需要安装 Linux 虚拟机来运行本项目。

## 前提与路径

已验证的硬件为 RTX 5090 32 GB、约 117 GiB 内存、Ubuntu 22.04.5，NVIDIA 驱动 595.58.03。其他硬件需自行完成 GPU 和渲染检查，不能把本轮耗时直接当成它们的预测。

准备已经挂载且可写的独立数据盘，例如 `/data`。建议为源码、双环境、检查点、缓存和录像预留足够空间；本项目不会创建分区或格式化磁盘。`init_workspace.sh` 会检查挂载位置与系统盘是否不同，已有环境文件时拒绝覆盖。

```bash
git clone https://github.com/zuytong/pi05-vggt.git "$HOME/pi05-vggt"
PI_VGGT="$HOME/pi05-vggt"
mountpoint /data
df -h /data
bash "$PI_VGGT/environment/init_workspace.sh" /data
source "$HOME/pi_libero_env.sh"
```

现有服务器已经有 `$HOME/pi_libero_env.sh` 时，跳过初始化，直接 source。工作目录默认成为 `/data/pi_libero`；下面均使用 `$PI_WORK`，不需要个人用户名、公网地址或特定云平台。

## 基础工具、固定源码与双环境

安装系统工具，使用已有 uv 或按其官方说明安装：

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs curl tmux ffmpeg build-essential clang \
  python3-pip ca-certificates unzip util-linux libegl1 libegl1-mesa-dev \
  libgl1-mesa-glx libgles2 libglew-dev libglfw3-dev libglib2.0-0 \
  libsm6 libxrender1 libxext6
python3 -m pip install --no-cache-dir --only-binary=:all: \
  --target "$PI_WORK/uv-pypi" 'uv==0.12.23'
install -m 755 "$PI_WORK/uv-pypi/bin/uv" "$PI_WORK/tools/uv"
uv --version
bash "$PI_VGGT/environment/checkout_openpi.sh"
```

获取脚本固定 OpenPI 提交并获取其固定子模块。网络必须能访问 GitHub、Python 包源和 Google Cloud Storage；使用自己的代理设置，不提交代理账号或 SSH 配置。

```bash
cd "$PI_WORK/openpi"
uv venv --python 3.11.9 .venv
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --no-dev
uv pip install --python .venv/bin/python --no-deps -e .
```

本轮 RTX 5090 使用 JAX 0.5.3 和 `nvidia-cuda-nvcc-cu12==12.9.41` 的组合通过模型推理。原锁文件中的 NVCC 版本不能代表这次已验证的 Blackwell 组合；在采用本轮 5090 路线时，仅对这一项应用已记录版本：

```bash
uv pip install --python .venv/bin/python 'nvidia-cuda-nvcc-cu12==12.9.41'
```

这条 GPU 适配命令在 frozen 同步后执行，并单独记录；不把它描述成未经调整的原锁文件安装。其他 GPU 不应只因为这份指南而盲目升级依赖。完整实际包记录见 [模型环境记录](../environment/server-packages.txt)。

```bash
uv venv --python 3.8.20 "$PI_WORK/libero-venv"
uv pip sync --python "$PI_WORK/libero-venv/bin/python" \
  examples/libero/requirements.txt third_party/libero/requirements.txt \
  packages/openpi-client/pyproject.toml \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy=unsafe-best-match
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<YAML
benchmark_root: $PI_WORK/openpi/third_party/libero/libero/libero
bddl_files: $PI_WORK/openpi/third_party/libero/libero/libero/bddl_files
init_states: $PI_WORK/openpi/third_party/libero/libero/libero/init_files
datasets: $PI_WORK/openpi/third_party/libero/libero/datasets
assets: $PI_WORK/openpi/third_party/libero/libero/libero/assets
YAML
```

任务定义、资产和固定初态由 LIBERO 源码提供。训练示范通过本仓库的选择脚本下载，按轨迹划分训练和验证。

## 先检查 GPU、渲染与检查点

```bash
cd "$PI_WORK/openpi"
.venv/bin/python "$PI_VGGT/environment/check_gpu.py"
"$PI_WORK/libero-venv/bin/python" "$PI_VGGT/environment/check_render.py"
.venv/bin/python "$PI_VGGT/environment/checkpoint_download.py" --repair
```

GPU 检查需要实际运算通过；渲染检查需生成并查看 `$PI_WORK/results/render_probe.png`。检查点工具根据官方对象大小与 CRC32C 检查，仅修复未通过的文件，保留已通过的文件。它固定模型路径为 `models/openpi-assets/checkpoints/pi05_libero`。




后续的教师特征提取、LoRA 训练与配对评测见本仓库的[实验运行说明](../README.md)。
