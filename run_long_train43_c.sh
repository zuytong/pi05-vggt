#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_vggt_sf
cd "$root/experiments/long_train43_c"
mountpoint -q /data
source "$HOME/pi_libero_env.sh"
export PYTHONPATH="$PWD/overlay:${PYTHONPATH:-}"
policy_python="$PI_WORK/openpi/.venv/bin/python"
sim_python="$PI_WORK/libero-venv/bin/python"
port=8014
server_pid=

stop_server() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=
    fi
}
finish() {
    local status=$?
    trap - EXIT
    stop_server
    printf '%s\n' "$status" > logs/run.exit
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

exec 9>"$root/.gpu-smoke.lock"
flock -n 9
sha256sum -c sources.sha256
sha256sum -c inputs.sha256
test "$(df -B1 --output=avail /data | tail -1)" -ge 10737418240
test ! -e training-C
test ! -e eval-seed0-C
test ! -e eval-seed1-C

"$policy_python" -u train_goal.py data formal training-C --group C --seed 43 --steps 1000 \
    --check-alignment >logs/train-C.log 2>&1
"$policy_python" -u verify_c_followup.py . >logs/verify-training.log 2>&1
sha256sum training-C/adapters_1000.npz >weights.sha256

for seed in 0 1; do
    sha256sum -c weights.sha256
    "$policy_python" -u serve_goal.py --port "$port" --adapter training-C/adapters_1000.npz \
        >"logs/serve-seed$seed-C.log" 2>&1 &
    server_pid=$!
    deadline=$((SECONDS + 300))
    until curl --noproxy '*' -fsS "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; do
        if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
            tail -20 "logs/serve-seed$seed-C.log" >&2
            exit 1
        fi
        sleep 2
    done
    "$sim_python" -u evaluate_goal.py "eval-seed$seed-C" --port "$port" --suite libero_10 \
        --videos --seed "$seed" --trials 50 >"logs/eval-seed$seed-C.log" 2>&1
    stop_server
    test "$(wc -l < "eval-seed$seed-C/episodes.jsonl")" -eq 500
done

sha256sum -c weights.sha256
sha256sum -c sources.sha256
python3 compare_c_followup.py . >logs/compare.log 2>&1
