#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
run="$root/experiments/spatial_v1"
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
test ! -f "$run/data/manifest.json"
for attempt in 1 2 3; do
    printf '%s retry_existing_split_attempt_%s\n' "$(date --iso-8601=seconds)" "$attempt"
    if timeout 1200 "$root/.venv-probe/bin/python" -u "$run/tools/prepare_data.py" \
        --root "$run/data" --sources "$run/tools/sources.json" --protocol "$run/protocol.json" \
        > "$run/logs/prepare-data-retry-$attempt.log" 2>&1; then
        printf '%s download_complete\n' "$(date --iso-8601=seconds)"
        exit 0
    fi
    sleep 3
done
exit 1
