#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
pilot="$root/experiments/pilot_v1"
run="$root/experiments/followup_43_v1"
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec 9> "$root/experiments/followup.lock"
flock -n 9
source "$HOME/pi_libero_env.sh"
source "$source_dir/runtime_env.sh"
policy_python=/data/pi_libero/openpi/.venv/bin/python
sim_python="$root/.venv-sim/bin/python"
probe_python="$root/.venv-probe/bin/python"
export PYTHONPATH="$root/overlay:$run/tools"
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
server_pid=
budget_started=$SECONDS

"$probe_python" - "$source_dir" "$run" "$pilot" "$root" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys

source, run, pilot, root = map(Path, sys.argv[1:])
if (pilot / "completion.exit").read_text().strip() != "0":
    raise ValueError("The preceding pilot has not passed its completion gate")
if shutil.disk_usage(root).free < 3 * 1024**3:
    raise ValueError("Insufficient free data disk space")
with socket.socket() as check:
    check.bind(("127.0.0.1", 8020))
expected = json.loads((source / "source-sha256.json").read_text())
for name, value in expected.items():
    if hashlib.sha256((source / name).read_bytes()).hexdigest() != value:
        raise ValueError("A deployed experiment file failed its hash check")
run.mkdir()
(run / "logs").mkdir()
(run / "inputs").mkdir()
shutil.copytree(source, run / "tools", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(pilot / "eval-A", run / "eval-A")
shutil.copy2(root / "cases/cases.json", run / "inputs/cases.json")
shutil.copy2(root / "results/model-spec.json", run / "inputs/model-spec.json")
shutil.copy2(source / "followup-43-protocol.json", run / "protocol.json")
files = [root / "cases/cases.json", root / "results/model-spec.json", root / "data/pilot/manifest.json",
         pilot / "training-controls.json", pilot / "comparison.json"]
files.extend(pilot / f"eval-{group}/episodes.jsonl" for group in "ABCD")
files.extend((run / "inputs/cases.json", run / "inputs/model-spec.json", run / "protocol.json"))
files.extend(path for path in (run / "tools").iterdir() if path.is_file())
files.extend(path for path in (root / "overlay").rglob("*.py"))
lock = {"sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
(run / "inputs/input-lock.json").write_text(json.dumps(lock, indent=2) + "\n")
PY

finish() {
    local result=$?
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    printf '%s\n' "$result" > "$run/followup.exit"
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
    local value=$((5400 - SECONDS + budget_started))
    if ((value <= 0)); then
        printf 'The follow-up reached its 90-minute execution limit.\n' >&2
        return 1
    fi
    printf '%s\n' "$value"
}

evaluate() {
    local label="$1" adapter="$2" resume="$3"
    local -a server_extra=() eval_extra=()
    if [[ -n "$adapter" ]]; then server_extra+=(--adapter "$adapter"); fi
    if [[ "$resume" = yes ]]; then eval_extra+=(--resume); fi
    "$policy_python" -u serve_robotwin.py --model-spec "$run/inputs/model-spec.json" \
        --port 8020 "${server_extra[@]}" > "$run/logs/server-$label.log" 2>&1 &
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
    PYTHONPATH="$run/tools:/data/pi_libero/openpi/packages/openpi-client/src" \
        timeout "$(remaining)" "$sim_python" -u evaluate_robotwin.py --robotwin "$root/sources/RoboTwin" \
        --cases "$run/inputs/cases.json" --output "$run/eval-$label" --trials 10 --strategy-seed 0 \
        "${eval_extra[@]}" > "$run/logs/eval-$label.log" 2>&1
    kill "$server_pid"
    wait "$server_pid" 2>/dev/null || true
    server_pid=
}

status evaluating_original_policy_remaining_16
evaluate A "" yes
"$probe_python" analyze_followup.py --run "$run" --pilot "$pilot" --baseline-only \
    > "$run/logs/baseline-comparison.log" 2>&1
status training_seed_43_B
for group in B C; do
    status "training_seed_43_$group"
    timeout "$(remaining)" "$policy_python" -u train_robotwin.py --model-spec "$run/inputs/model-spec.json" \
        --dataset "$root/data/pilot" --output "$run/train-$group" --group "$group" --steps 50 --seed 43 \
        > "$run/logs/train-$group.log" 2>&1
done
"$probe_python" analyze_followup.py --run "$run" --pilot "$pilot" --training-only \
    > "$run/logs/training-controls.log" 2>&1
for group in B C; do
    status "evaluating_seed_43_$group"
    evaluate "$group" "$run/train-$group/adapters_0050.npz" no
done
status verifying_complete_followup
"$probe_python" analyze_followup.py --run "$run" --pilot "$pilot" > "$run/logs/comparison.log" 2>&1
status complete
