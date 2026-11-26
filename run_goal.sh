#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_vggt_sf
suite="${2:-libero_goal}"
case "$suite" in
    libero_goal) experiment=goal_v1; port=8011 ;;
    libero_10) experiment=long_v1; port=8012 ;;
    *) printf 'Unsupported suite: %s\n' "$suite" >&2; exit 2 ;;
esac
mountpoint -q /data
cd "$root/experiments/$experiment"
source "$HOME/pi_libero_env.sh"
export PYTHONPATH="$PWD/overlay:$PYTHONPATH"
policy_python="$PI_WORK/openpi/.venv/bin/python"
sim_python="$PI_WORK/libero-venv/bin/python"
teacher_python="$root/.venv-vggt/bin/python"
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
    local label="$1" adapter="$2"
    shift 2
    local -a policy_args=(--port "$port")
    if [[ -n "$adapter" ]]; then
        policy_args+=(--adapter "$adapter")
    fi
    test ! -e "eval-$label"
    "$policy_python" -u serve_goal.py "${policy_args[@]}" >"logs/serve-$label.log" 2>&1 &
    server_pid=$!
    local deadline=$((SECONDS + 300))
    until curl --noproxy '*' -fsS "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; do
        if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
            tail -20 "logs/serve-$label.log" >&2
            return 1
        fi
        sleep 2
    done
    "$sim_python" -u evaluate_goal.py "eval-$label" --port "$port" --suite "$suite" --videos "$@" >"logs/eval-$label.log" 2>&1
    stop_server
}

exec 9>"$root/.gpu-smoke.lock"
flock 9

case "${1:-}" in
    long-position)
        test "$suite" = libero_10
        test "$(cat logs/retest-seed1.exit)" = 0
        test ! -e formal-D
        PYTHONPATH="$root/sources/vggt" "$teacher_python" -u prepare_position.py position.npy \
            --reference "$root/sources/spatial-forcing/openvla-SF/prismatic/util/pooling_utils.py" \
            --dataset formal >logs/prepare-position.log 2>&1
        "$policy_python" -u train_goal.py data formal formal-D --group D --steps 1000 \
            --teacher-position position.npy --check-alignment >logs/train-formal-D.log 2>&1
        for seed in 0 1; do
            evaluate "position-seed$seed-D" formal-D/adapters_1000.npz --seed "$seed" --trials 50
            test "$(wc -l < "eval-position-seed$seed-D/episodes.jsonl")" -eq 500
        done
        python3 compare_position.py . position-two-seed-comparison.json
        ;;
    long-retest)
        test "$suite" = libero_10
        test "$(cat logs/formal.exit)" = 0
        sha256sum -c logs/retest-seed1-weights.sha256
        for group in B C; do
            evaluate "seed1-$group" "formal-$group/adapters_1000.npz" --seed 1 --trials 50
            test "$(wc -l < "eval-seed1-$group/episodes.jsonl")" -eq 500
        done
        sha256sum -c logs/retest-seed1-weights.sha256
        python3 compare_long_repeat.py . long-two-seed-comparison.json
        ;;
    long-pilot)
        test "$suite" = libero_10
        PYTHONPATH="$root/sources/vggt" "$teacher_python" -u prepare_data.py data pilot \
            "$root/weights/vggt-1b.safetensors" --pilot-tasks 0 8 >logs/teacher-pilot.log 2>&1
        for group in B C; do
            local_args=()
            if [[ "$group" == C ]]; then
                local_args+=(--check-alignment)
            fi
            "$policy_python" -u train_goal.py data pilot "pilot-$group" --group "$group" --steps 50 \
                "${local_args[@]}" >"logs/train-pilot-$group.log" 2>&1
        done
        evaluate pilot-A "" --tasks 0 8 --trials 1
        for group in B C; do
            evaluate "pilot-$group" "pilot-$group/adapters_0050.npz" --tasks 0 8 --trials 1
        done
        ;;
    baseline)
        evaluate formal-A "" --seed 0 --trials 50
        test "$(wc -l < eval-formal-A/episodes.jsonl)" -eq 500
        ;;
    pilot)
        test "$(cat logs/train-pilot-C.exit)" = 0
        "$policy_python" -u train_goal.py data pilot pilot-B --group B --steps 50 >logs/train-pilot-B.log 2>&1
        "$policy_python" -u serve_goal.py --check-initial-equivalence >logs/initial-equivalence.log 2>&1
        evaluate pilot-B pilot-B/adapters_0050.npz --tasks 3 9 --trials 1
        evaluate pilot-C pilot-C/adapters_0050.npz --tasks 3 9 --trials 1
        ;;
    cache)
        test "$(cat logs/formal-data.exit)" = 0
        test "$(df -B1 --output=avail /data | tail -1)" -ge 16106127360
        PYTHONPATH="$root/sources/vggt" "$teacher_python" -u prepare_data.py data formal \
            "$root/weights/vggt-1b.safetensors" --formal
        ;;
    formal)
        test "$(cat logs/pilot.exit)" = 0
        test "$(cat logs/formal-cache.exit)" = 0
        for group in B C; do
            "$policy_python" -u train_goal.py data formal "formal-$group" --group "$group" --steps 1000 \
                >"logs/train-formal-$group.log" 2>&1
        done
        comparison_args=()
        if [[ "$suite" == libero_10 ]]; then
            evaluate formal-A "" --seed 0 --trials 50
            comparison_args+=(--baseline eval-formal-A)
        fi
        for group in B C; do
            evaluate "formal-$group" "formal-$group/adapters_1000.npz"
        done
        python3 compare_goal.py eval-formal-B eval-formal-C formal-comparison.json "${comparison_args[@]}"
        ;;
    *)
        printf 'Usage: %s {baseline|pilot|long-pilot|cache|formal|long-retest|long-position} [libero_goal|libero_10]\n' "$0" >&2
        exit 2
        ;;
esac
