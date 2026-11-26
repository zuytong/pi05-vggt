#!/usr/bin/env bash
set -euo pipefail
run=/data/pi_robotwin_vggt/experiments/spatial_v1
source "$HOME/pi_libero_env.sh"
source "$run/tools/runtime_env.sh"
export http_proxy=http://127.0.0.1:17890
export https_proxy="$http_proxy"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$http_proxy"
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
finish() {
    local result=$?
    printf '%s\n' "$result" > "$run/data-recovery.exit"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
timeout 4200 /data/pi_robotwin_vggt/.venv-probe/bin/python -u "$run/recovery/prepare_spatial_data_offline.py"
