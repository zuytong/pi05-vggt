#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
run="$root/experiments/pilot_v1"
source "$HOME/pi_libero_env.sh"
source "$root/tools/runtime_env.sh"
export PYTHONPATH="$root/overlay:$root/tools"
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
server_pid=
finish() {
    local result=$?
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    printf '%s\n' "$result" > "$run/completion.exit"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
until [[ -f "$run/pilot.exit" ]]; do sleep 3; done
if [[ "$(cat "$run/pilot.exit")" = 0 ]]; then exit 0; fi
test "$(cat "$run/pilot.exit")" = 124
cd "$root/tools"
"$root/.venv-probe/bin/python" - "$run" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
r = Path(sys.argv[1])
locked = json.loads((r / "training-controls.json").read_text())
for group in "BCD":
    path = r / f"train-{group}/adapters_0050.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != locked["adapter_sha256"][group]:
        raise ValueError("A locked policy checkpoint changed")
for group in "BC":
    report = json.loads((r / f"eval-{group}/verification.json").read_text())
    if not report["passed"] or report["episodes"] != 20:
        raise ValueError("The completed control evaluations are not intact")
PY
printf '%s completing_remaining_D_cases\n' "$(date --iso-8601=seconds)" > "$run/status.txt"
/data/pi_libero/openpi/.venv/bin/python -u serve_robotwin.py --model-spec "$root/results/model-spec.json" \
    --adapter "$run/train-D/adapters_0050.npz" --port 8020 > "$run/logs/server-D-resume.log" 2>&1 &
server_pid=$!
deadline=$((SECONDS + 300))
until curl --noproxy '*' -fsS http://127.0.0.1:8020/healthz > /dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then exit 1; fi
    sleep 2
done
PYTHONPATH="$root/tools:/data/pi_libero/openpi/packages/openpi-client/src" \
    timeout 600 "$root/.venv-sim/bin/python" -u evaluate_robotwin.py --robotwin "$root/sources/RoboTwin" \
    --cases "$root/cases/cases.json" --output "$run/eval-D" --resume > "$run/logs/eval-D-resume.log" 2>&1
kill "$server_pid"
wait "$server_pid" 2>/dev/null || true
server_pid=
"$root/.venv-probe/bin/python" analyze_pilot.py --run "$run" > "$run/logs/comparison.log" 2>&1
printf '%s complete_after_timeout_resume\n' "$(date --iso-8601=seconds)" > "$run/status.txt"
