#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
run="$root/experiments/spatial_fresh_v1"
exec 9> "$root/experiments/followup.lock"
flock -n 9
source "$HOME/pi_libero_env.sh"
source "$run/tools/runtime_env.sh"
export PYTHONPATH="$root/overlay:$run/tools"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
export NO_PROXY=127.0.0.1,localhost,::1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
policy_python=/data/pi_libero/openpi/.venv/bin/python
sim_python="$root/.venv-sim/bin/python"
probe_python="$root/.venv-probe/bin/python"
server_pid=
started=$SECONDS

finish() {
    local result=$?
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    printf '%s\n' "$result" > "$run/fresh.exit"
    if ((result != 0)); then
        printf '%s stopped_exit_%s\n' "$(date --iso-8601=seconds)" "$result" > "$run/status.txt"
    fi
    printf 'exit_code=%s finished_at=%s\n' "$result" "$(date --iso-8601=seconds)"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

remaining() {
    local value=$((14400 - SECONDS + started))
    ((value > 0)) || return 1
    printf '%s\n' "$value"
}

status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$1" | tee "$run/status.txt"
}

cd "$run/tools"
status screening_unused_expert_cases
timeout "$(remaining)" "$sim_python" -u prepare_cases.py --robotwin "$root/sources/RoboTwin" \
    --output "$run/cases" > "$run/logs/screening.log" 2>&1
"$probe_python" verify_fresh_spatial.py --run "$run" --freeze > "$run/logs/case-freeze.log" 2>&1

for label in A B42 C01_42 B43 C01_43; do
    status "evaluating_$label"
    adapter=$("$probe_python" - "$run" "$label" <<'PY'
import json
from pathlib import Path
import shutil
import sys
run=Path(sys.argv[1])
if shutil.disk_usage(run).free < 2*1024**3:
    raise ValueError("The two-GiB data reserve has been reached")
models=json.loads((run/"inputs/models.json").read_text())["conditions"]
model=next(item for item in models if item["label"]==sys.argv[2])
print(model["adapter"] or "")
PY
)
    extra=()
    if [[ -n "$adapter" ]]; then extra+=(--adapter "$adapter"); fi
    "$policy_python" -u serve_robotwin.py --model-spec "$run/inputs/model-spec.json" --port 8020 \
        "${extra[@]}" > "$run/logs/server-$label.log" 2>&1 &
    server_pid=$!
    ready_deadline=$((SECONDS + 300))
    until curl --noproxy '*' -fsS http://127.0.0.1:8020/healthz > /dev/null 2>&1; do
        if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= ready_deadline)); then
            tail -n 15 "$run/logs/server-$label.log"
            exit 1
        fi
        sleep 2
    done
    kill -0 "$server_pid"
    directory=$("$probe_python" - "$run" "$label" <<'PY'
import json
from pathlib import Path
import sys
models=json.loads((Path(sys.argv[1])/"inputs/models.json").read_text())["conditions"]
print(next(item["directory"] for item in models if item["label"]==sys.argv[2]))
PY
)
    PYTHONPATH="$run/tools:/data/pi_libero/openpi/packages/openpi-client/src" \
        timeout "$(remaining)" "$sim_python" -u evaluate_robotwin.py --robotwin "$root/sources/RoboTwin" \
        --cases "$run/cases/cases.json" --output "$run/$directory" --trials 10 --strategy-seed 0 \
        > "$run/logs/eval-$label.log" 2>&1
    kill "$server_pid"
    wait "$server_pid" 2>/dev/null || true
    server_pid=
    "$probe_python" verify_fresh_spatial.py --run "$run" --condition "$label" \
        > "$run/logs/verification-$label.log" 2>&1
done
status verifying_all_fresh_rollouts
"$probe_python" verify_fresh_spatial.py --run "$run" > "$run/logs/comparison.log" 2>&1
status complete
