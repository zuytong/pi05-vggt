#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
run="$root/experiments/spatial_v1"
source_dir="$run/tools"
exec 9> "$root/experiments/followup.lock"
flock 9
source "$HOME/pi_libero_env.sh"
source "$source_dir/runtime_env.sh"
policy_python=/data/pi_libero/openpi/.venv/bin/python
sim_python="$root/.venv-sim/bin/python"
probe_python="$root/.venv-probe/bin/python"
teacher_python=/data/pi_vggt_sf/.venv-vggt/bin/python
export PYTHONPATH="$root/overlay:$run/tools"
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
export http_proxy=http://127.0.0.1:17890
export https_proxy="$http_proxy"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$http_proxy"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
server_pid=
data_pid=
elapsed=$("$probe_python" -c 'from datetime import datetime; print(int((datetime.now().astimezone()-datetime.fromisoformat("2026-11-21T22:47:01+08:00")).total_seconds()))')
budget_started=$((SECONDS - elapsed))

test -d "$run/tools"

finish() {
    local result=$?
    for pid in "$server_pid" "$data_pid"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    printf '%s\n' "$result" > "$run/completion.exit"
    if ((result != 0)); then
        printf '%s stopped_exit_%s\n' "$(date --iso-8601=seconds)" "$result" > "$run/status.txt"
    fi
    printf 'exit_code=%s finished_at=%s\n' "$result" "$(date --iso-8601=seconds)"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cd "$run/tools"

status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$1" | tee "$run/status.txt"
}

remaining() {
    local value=$((14400 - SECONDS + budget_started))
    if ((value <= 0)); then return 1; fi
    printf '%s\n' "$value"
}

start_server() {
    local label="$1" adapter="$2"
    local -a extra=()
    if [[ -n "$adapter" ]]; then extra+=(--adapter "$adapter"); fi
    "$policy_python" -u serve_robotwin.py --model-spec "$run/inputs/model-spec.json" \
        --port 8020 "${extra[@]}" > "$run/logs/server-$label.log" 2>&1 &
    server_pid=$!
    local deadline=$((SECONDS + 300))
    until curl --noproxy '*' -fsS http://127.0.0.1:8020/healthz > /dev/null 2>&1; do
        if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
            tail -n 18 "$run/logs/server-$label.log"
            return 1
        fi
        sleep 2
    done
}

stop_server() {
    kill "$server_pid"
    wait "$server_pid" 2>/dev/null || true
    server_pid=
}

evaluate() {
    local output="$1" label="$2"
    PYTHONPATH="$run/tools:/data/pi_libero/openpi/packages/openpi-client/src" \
        timeout "$(remaining)" "$sim_python" -u evaluate_robotwin.py --robotwin "$root/sources/RoboTwin" \
        --cases "$run/cases/cases.json" --output "$output" --trials 10 --strategy-seed 0 \
        > "$run/logs/eval-$label.log" 2>&1
}

until [[ -f "$run/spatial.exit" ]]; do sleep 5; done
if [[ "$(cat "$run/spatial.exit")" = 0 ]]; then exit 0; fi
test "$(cat "$run/spatial.exit")" = 1
"$probe_python" - "$run" <<'PY'
import json
from pathlib import Path
import sys
run=Path(sys.argv[1])
gate=json.loads((run/"baseline-gate.json").read_text())
if not gate["passed"] or not gate["proceed_to_training"]:
    raise ValueError("No approved baseline gate is available")
original=(run.parent/"spatial_v1.launch.log").read_text()
if " finishing_training_data" not in original:
    raise ValueError("The original process stopped before the failed download dependency")
if "IncompleteRead" not in (run/"logs/prepare-data.log").read_text():
    raise ValueError("The original data failure is not the reviewed connection interruption")
PY
status waiting_for_verified_data_recovery
until [[ -f "$run/data-recovery.exit" ]]; do sleep 5; done
test "$(cat "$run/data-recovery.exit")" = 0
"$probe_python" verify_spatial.py --run "$run" --mode gate > "$run/logs/baseline-gate-recovery.log" 2>&1
status finishing_training_data_after_network_recovery
"$probe_python" -u export_samples.py --dataset "$run/data" --robotwin "$root/sources/RoboTwin" \
    > "$run/logs/export-samples.log" 2>&1
status caching_teacher_targets
PYTHONPATH="$run/tools:/data/pi_vggt_sf/sources/vggt" timeout "$(remaining)" "$teacher_python" -u cache_teacher.py \
    --dataset "$run/data" --robotwin "$root/sources/RoboTwin" \
    --checkpoint /data/pi_vggt_sf/weights/vggt-1b.safetensors \
    --position "$root/results/teacher_probe/position.npy" > "$run/logs/cache-teacher.log" 2>&1
"$probe_python" verify_spatial.py --run "$run" --mode data > "$run/logs/data-verification.log" 2>&1
"$policy_python" verify_data_interface.py --dataset "$run/data" --output "$run/data-interface.json" \
    > "$run/logs/data-interface.log" 2>&1
timeout "$(remaining)" "$policy_python" -u serve_robotwin.py --model-spec "$run/inputs/model-spec.json" \
    --dataset "$run/data" --check-initial-equivalence "$run/initial-equivalence.json" \
    > "$run/logs/initial-equivalence.log" 2>&1
for seed in 42 43; do
    mkdir "$run/seed$seed"
    for group in B C; do
        status "training_seed_${seed}_$group"
        "$probe_python" - "$run" <<'PY'
from pathlib import Path
import shutil
import sys
if shutil.disk_usage(Path(sys.argv[1])).free<4*1024**3:
    raise ValueError("Insufficient free disk space for another paired training run")
PY
        timeout "$(remaining)" "$policy_python" -u train_robotwin.py --model-spec "$run/inputs/model-spec.json" \
            --dataset "$run/data" --output "$run/seed$seed/train-$group" --group "$group" --steps 500 --seed "$seed" \
            > "$run/logs/train-$seed-$group.log" 2>&1
    done
    "$probe_python" verify_spatial.py --run "$run" --mode training --seed "$seed" \
        > "$run/logs/training-controls-$seed.log" 2>&1
    for group in B C; do
        status "evaluating_seed_${seed}_$group"
        start_server "$seed-$group" "$run/seed$seed/train-$group/adapters_0500.npz"
        evaluate "$run/seed$seed/eval-$group" "$seed-$group"
        stop_server
    done
done
status verifying_complete_spatial_experiment
"$probe_python" verify_spatial.py --run "$run" --mode comparison > "$run/logs/comparison.log" 2>&1
status complete_after_data_recovery
