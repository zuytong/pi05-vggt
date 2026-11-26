#!/usr/bin/env bash
set -euo pipefail
run=/home/ubuntu/robotwin_evaluations/spatial_corrected_alignment_v1
root=/data/pi_robotwin_vggt
exec 9> "$root/experiments/followup.lock"
flock -n 9
[[ "$(cat "$run/audit/cpu.exit")" == 0 ]]
source "$HOME/pi_libero_env.sh"
source "$run/tools/runtime_env.sh"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
export HF_HUB_OFFLINE=1
export NO_PROXY=127.0.0.1,localhost,::1
export TMPDIR="$run/tmp"
mkdir -p "$TMPDIR"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
finish() { printf '%s\n' "$?" > "$run/audit/gpu.exit"; }
trap finish EXIT
printf '%s building_corrected_teacher_cache\n' "$(date --iso-8601=seconds)" > "$run/status.txt"
PYTHONPATH="/data/pi_vggt_sf/sources/vggt:$run/tools" \
    /data/pi_vggt_sf/.venv-vggt/bin/python -u "$run/tools/build_corrected_teacher.py" \
    --dataset "$run/data" --checkpoint /data/pi_vggt_sf/weights/vggt-1b.safetensors \
    > "$run/logs/corrected-teacher.log" 2>&1
export PYTHONPATH="$root/overlay:$run/tools"
for seed in 42 43; do
    printf '%s checking_model_controls_seed_%s\n' "$(date --iso-8601=seconds)" "$seed" > "$run/status.txt"
    /data/pi_libero/openpi/.venv/bin/python -u "$run/tools/audit_runtime_controls.py" \
        --mode gpu --seed "$seed" --dataset "$run/data" --output "$run/audit" \
        > "$run/logs/gpu-audit-$seed.log" 2>&1
done
printf '%s awaiting_review_of_completed_checks\n' "$(date --iso-8601=seconds)" > "$run/status.txt"
