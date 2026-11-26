#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
run="$root/experiments/spatial_v1"
source_dir="$run/tools"
control="$run/resume-20261123"
exec 9> "$root/experiments/followup.lock"
flock -n 9
source "$HOME/pi_libero_env.sh"
source "$source_dir/runtime_env.sh"
policy_python=/data/pi_libero/openpi/.venv/bin/python
sim_python="$root/.venv-sim/bin/python"
probe_python="$root/.venv-probe/bin/python"
teacher_python=/data/pi_vggt_sf/.venv-vggt/bin/python
export PYTHONPATH="$root/overlay:$run/tools"
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
server_pid=
data_pid=
budget_started=$SECONDS

"$probe_python" - "$control/pre-resume-verification.json" <<'PY'
import json
from pathlib import Path
import sys
verification = json.loads(Path(sys.argv[1]).read_text())
if not verification["passed"] or not verification["user_authorized_resume"]:
    raise ValueError("The preserved experiment has not passed its resumption checks")
PY

finish() {
    local result=$?
    for pid in "$server_pid" "$data_pid"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    printf '%s\n' "$result" > "$run/resume.exit"
    if ((result != 0)); then
        printf '%s resume_stopped_exit_%s\n' "$(date --iso-8601=seconds)" "$result" > "$run/status.txt"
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
    local value=$((11946 - SECONDS + budget_started))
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

status exporting_verified_preserved_data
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
status complete_after_user_resume
