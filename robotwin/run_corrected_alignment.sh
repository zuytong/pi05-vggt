#!/usr/bin/env bash
set -euo pipefail
run=/home/ubuntu/robotwin_evaluations/spatial_corrected_alignment_v1
source "$HOME/pi_libero_env.sh"
source "$run/tools/runtime_env.sh"
export PYTHONPATH="/data/pi_robotwin_vggt/overlay:$run/tools"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
export HF_HUB_OFFLINE=1
export NO_PROXY=127.0.0.1,localhost,::1
export TMPDIR="$run/tmp"
mkdir -p "$TMPDIR"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
exec /data/pi_robotwin_vggt/.venv-probe/bin/python -u "$run/tools/run_corrected_alignment.py"
