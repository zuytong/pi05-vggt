#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
source "$HOME/pi_libero_env.sh"
source "$root/tools/runtime_env.sh"
policy_python=/data/pi_libero/openpi/.venv/bin/python
sim_python="$root/.venv-sim/bin/python"
run="$root/experiments/pilot_v1"
mkdir -p "$run/logs"
cd "$root/tools"
export PYTHONPATH="$root/overlay:$root/tools"
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
server_pid=
monitor_pid=
budget_started=
rm -f -- "$run/pilot.exit"

finish() {
    local result=$?
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    if [[ -n "$monitor_pid" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    printf '%s\n' "$result" > "$run/pilot.exit"
    printf 'exit_code=%s finished_at=%s\n' "$result" "$(date --iso-8601=seconds)"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$1" | tee "$run/status.txt"
}

remaining() {
    local value=$((3600 - SECONDS + budget_started))
    if ((value <= 0)); then
        printf 'Pilot reached its one-hour execution limit.\n' >&2
        return 1
    fi
    printf '%s\n' "$value"
}

evaluate() {
    local label="$1" adapter="$2" trials="$3"
    local -a extra=()
    if [[ -n "$adapter" ]]; then
        extra+=(--adapter "$adapter")
    fi
    "$policy_python" -u serve_robotwin.py --model-spec "$root/results/model-spec.json" \
        --port 8020 "${extra[@]}" > "$run/logs/server-$label.log" 2>&1 &
    server_pid=$!
    local allowance
    allowance=$(remaining)
    ((allowance > 300)) && allowance=300
    local deadline=$((SECONDS + allowance))
    until curl --noproxy '*' -fsS http://127.0.0.1:8020/healthz > /dev/null 2>&1; do
        if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
            tail -n 18 "$run/logs/server-$label.log"
            return 1
        fi
        sleep 2
    done
    PYTHONPATH="$root/tools:/data/pi_libero/openpi/packages/openpi-client/src" \
        timeout "$(remaining)" "$sim_python" -u evaluate_robotwin.py --robotwin "$root/sources/RoboTwin" \
        --cases "$root/cases/cases.json" --output "$run/eval-$label" --trials "$trials" \
        > "$run/logs/eval-$label.log" 2>&1
    kill "$server_pid"
    wait "$server_pid" 2>/dev/null || true
    server_pid=
}

status waiting_for_checkpoint
until [[ -f "$root/results/checkpoint-inventory.json" ]]; do
    if [[ -f "$root/results/checkpoint-download.exit" ]] && [[ "$(cat "$root/results/checkpoint-download.exit")" != 0 ]]; then
        printf 'Checkpoint preparation failed; preserve the saved ranges.\n' >&2
        exit 1
    fi
    sleep 10
done
status extracting_checkpoint
if [[ ! -f "$root/results/extracted-checkpoint.json" ]]; then
    "$root/.venv-probe/bin/python" extract_checkpoint.py --root "$root" > "$run/logs/extract.log" 2>&1
fi
status waiting_for_model_configuration_verification
until [[ -f "$root/results/model-spec.json" ]]; do
    sleep 5
done
until [[ -f "$root/results/prepare-cases.exit" ]]; do
    sleep 5
done
test "$(cat "$root/results/prepare-cases.exit")" = 0
budget_started=$SECONDS
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 \
    > "$run/gpu-memory.csv" &
monitor_pid=$!
status checking_initial_policy
timeout "$(remaining)" "$policy_python" -u serve_robotwin.py --model-spec "$root/results/model-spec.json" \
    --dataset "$root/data/pilot" --check-initial-equivalence "$run/initial-equivalence.json" \
    > "$run/logs/initial-equivalence.log" 2>&1
status evaluating_original_policy
evaluate A "" 2
"$root/.venv-probe/bin/python" - "$run" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
report = json.loads((root / "eval-A/verification.json").read_text())
if not report["passed"] or report["episodes"] != 4 or report["successes"] == 0:
    raise ValueError("Original policy calibration requires investigation before training")
PY
status training_paired_controls
for group in B C D; do
    timeout "$(remaining)" "$policy_python" -u train_robotwin.py --model-spec "$root/results/model-spec.json" \
        --dataset "$root/data/pilot" --output "$run/train-$group" --group "$group" --steps 50 \
        > "$run/logs/train-$group.log" 2>&1
done
"$root/.venv-probe/bin/python" analyze_pilot.py --run "$run" --training-only > "$run/logs/training-controls.log" 2>&1
for group in B C D; do
    status "evaluating_$group"
    evaluate "$group" "$run/train-$group/adapters_0050.npz" 10
done
"$root/.venv-probe/bin/python" analyze_pilot.py --run "$run" > "$run/logs/comparison.log" 2>&1
status complete
