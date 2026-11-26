#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_vggt_sf
cd "$root/experiments/long_train43_bd"
mountpoint -q /data
source "$HOME/pi_libero_env.sh"
export PYTHONPATH="$PWD/overlay:$PYTHONPATH"
policy_python="$PI_WORK/openpi/.venv/bin/python"
sim_python="$PI_WORK/libero-venv/bin/python"
port=8013
server_pid=

stop_server() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=
    fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

evaluate() {
    local seed="$1" group="$2" label="seed$1-$2"
    test ! -e "eval-$label"
    sha256sum -c weights.sha256
    "$policy_python" -u serve_goal.py --port "$port" --adapter "training-$group/adapters_1000.npz" \
        >"logs/serve-$label.log" 2>&1 &
    server_pid=$!
    local deadline=$((SECONDS + 300))
    until curl --noproxy '*' -fsS "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; do
        if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
            tail -20 "logs/serve-$label.log" >&2
            return 1
        fi
        sleep 2
    done
    "$sim_python" -u evaluate_goal.py "eval-$label" --port "$port" --suite libero_10 \
        --videos --seed "$seed" --trials 50 >"logs/eval-$label.log" 2>&1
    stop_server
    test "$(wc -l < "eval-$label/episodes.jsonl")" -eq 500
}

exec 9>"$root/.gpu-smoke.lock"
flock -n 9
sha256sum -c inputs.sha256
test "$(df -B1 --output=avail /data | tail -1)" -ge 10737418240
test ! -e training-B
test ! -e training-D

for group in B D; do
    args=()
    if [[ "$group" == D ]]; then
        args+=(--teacher-position position.npy --check-alignment)
    fi
    "$policy_python" -u train_goal.py data formal "training-$group" --group "$group" \
        --seed 43 --steps 1000 "${args[@]}" >"logs/train-$group.log" 2>&1
done
"$policy_python" -u verify_bd_training.py . >logs/verify-training.log 2>&1
sha256sum training-{B,D}/adapters_1000.npz >weights.sha256
for seed in 0 1; do
    for group in B D; do
        evaluate "$seed" "$group"
    done
done
sha256sum -c weights.sha256
python3 compare_bd_repeat.py . bd-two-seed-comparison.json
