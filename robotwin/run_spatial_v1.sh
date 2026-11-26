#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
run="$root/experiments/spatial_v1"
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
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
export http_proxy=http://127.0.0.1:17890
export https_proxy="$http_proxy"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$http_proxy"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
server_pid=
data_pid=
budget_started=$SECONDS

"$probe_python" - "$source_dir" "$run" "$root" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys
source, run, root = map(Path, sys.argv[1:])
if shutil.disk_usage(root).free < 6 * 1024**3:
    raise ValueError("The new experiment requires six GiB of free data disk space")
with socket.socket() as check:
    check.bind(("127.0.0.1", 8020))
for name,expected in json.loads((source/"source-sha256.json").read_text()).items():
    if hashlib.sha256((source/name).read_bytes()).hexdigest()!=expected:
        raise ValueError("The deployed experiment source failed verification")
run.mkdir()
(run/"logs").mkdir()
(run/"inputs").mkdir()
shutil.copytree(source,run/"tools",ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy2(source/"spatial-v1-protocol.json",run/"protocol.json")
shutil.copy2(root/"results/model-spec.json",run/"inputs/model-spec.json")
files=[root/"results/model-spec.json",run/"inputs/model-spec.json",run/"protocol.json"]
files.extend(path for path in (root/"overlay").rglob("*.py"))
files.extend(root/"sources/RoboTwin/envs"/(task+".py") for task in ("stack_blocks_three","blocks_ranking_size"))
lock={"sha256":{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
(run/"inputs/input-lock.json").write_text(json.dumps(lock,indent=2)+"\n")
PY

finish() {
    local result=$?
    for pid in "$server_pid" "$data_pid"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    printf '%s\n' "$result" > "$run/spatial.exit"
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

status preparing_data_and_diagnosing_common_failure
timeout 1500 "$probe_python" -u prepare_data.py --root "$run/data" --sources "$run/tools/sources.json" \
    --protocol "$run/protocol.json" > "$run/logs/prepare-data.log" 2>&1 &
data_pid=$!
start_server A ""
PYTHONPATH="$run/tools:/data/pi_libero/openpi/packages/openpi-client/src" \
    timeout 600 "$sim_python" -u diagnose_common_bottle.py --output "$run/bottle_diagnostic" \
    > "$run/logs/bottle-diagnostic.log" 2>&1
status screening_fixed_spatial_cases
PYTHONPATH="$run/tools" timeout "$(remaining)" "$sim_python" -u prepare_cases.py \
    --robotwin "$root/sources/RoboTwin" --output "$run/cases" > "$run/logs/prepare-cases.log" 2>&1
status evaluating_original_policy
evaluate "$run/eval-A" A
stop_server
"$probe_python" verify_spatial.py --run "$run" --mode gate > "$run/logs/baseline-gate.log" 2>&1
if ! "$probe_python" - "$run" <<'PY'
import json
from pathlib import Path
import sys
result=json.loads((Path(sys.argv[1])/"baseline-gate.json").read_text())
raise SystemExit(0 if result["proceed_to_training"] else 1)
PY
then
    status complete_baseline_gate_closed
    exit 0
fi
status finishing_training_data
if wait "$data_pid"; then
    data_pid=
else
    code=$?
    data_pid=
    exit "$code"
fi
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
status complete
