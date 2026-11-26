#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
run="$root/experiments/spatial_diagnostics_v1"
reference="$root/experiments/spatial_v1"
exec 9> "$root/experiments/followup.lock"
flock -n 9
source "$HOME/pi_libero_env.sh"
source "$reference/tools/runtime_env.sh"
export PYTHONPATH="$root/overlay:$reference/tools:$run/tools"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
export NO_PROXY=127.0.0.1,localhost,::1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
policy_python=/data/pi_libero/openpi/.venv/bin/python
probe_python="$root/.venv-probe/bin/python"
started=$SECONDS

finish() {
    local result=$?
    printf '%s\n' "$result" > "$run/diagnostics.exit"
    if ((result != 0)); then
        printf '%s stopped_exit_%s\n' "$(date --iso-8601=seconds)" "$result" > "$run/status.txt"
    fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for seed in 42 43; do
    for mode in equivalence gradients; do
        printf '%s %s_seed_%s\n' "$(date --iso-8601=seconds)" "$mode" "$seed" | tee "$run/status.txt"
        remaining=$((3600 - SECONDS + started))
        ((remaining > 0))
        timeout "$remaining" "$policy_python" -u "$run/tools/diagnose_spatial_alignment.py" \
            --reference "$reference" --output "$run/seed$seed/$mode" --mode "$mode" --seed "$seed" \
            > "$run/logs/$mode-$seed.log" 2>&1
    done
done
"$probe_python" "$run/tools/summarize_alignment_diagnostics.py" --run "$run" > "$run/logs/summary.log" 2>&1
printf '%s complete\n' "$(date --iso-8601=seconds)" | tee "$run/status.txt"
