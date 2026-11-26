#!/usr/bin/env bash
set -euo pipefail
run=/home/ubuntu/robotwin_evaluations/spatial_corrected_alignment_v1
source "$HOME/pi_libero_env.sh"
source "$run/tools/runtime_env.sh"
export PYTHONPATH="/data/pi_robotwin_vggt/overlay:$run/tools"
export JAX_PLATFORMS=cpu
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
finish() { printf '%s\n' "$?" > "$run/audit/cpu.exit"; }
trap finish EXIT
/data/pi_robotwin_vggt/.venv-probe/bin/python -u "$run/tools/audit_runtime_controls.py" \
    --mode raw --output "$run/audit" > "$run/logs/raw-audit.log" 2>&1
/data/pi_libero/openpi/.venv/bin/python -u "$run/tools/audit_runtime_controls.py" \
    --mode preprocessing --output "$run/audit" > "$run/logs/preprocessing-audit.log" 2>&1
