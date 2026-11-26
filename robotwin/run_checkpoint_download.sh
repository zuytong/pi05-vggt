#!/usr/bin/env bash
set -euo pipefail

ROBOTWIN_WORK=/data/pi_robotwin_vggt
source "$HOME/pi_vggt_proxy_env.sh"
export HF_HOME="$ROBOTWIN_WORK/cache/huggingface"
export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONNOUSERSITE=1
started_file="$ROBOTWIN_WORK/results/checkpoint-download.started"
if [[ ! -f "$started_file" ]]; then
    date +%s > "$started_file"
fi
remaining=$((7200 - $(date +%s) + $(cat "$started_file")))
if ((remaining <= 0)); then
    printf '124\n' > "$ROBOTWIN_WORK/results/checkpoint-download.exit"
    exit 124
fi
printf 'started_at=%s\n' "$(date --iso-8601=seconds)"
rm -f -- "$ROBOTWIN_WORK/results/checkpoint-download.exit"
set +e
timeout "$remaining" "$ROBOTWIN_WORK/.venv-download/bin/python" -u \
    "$ROBOTWIN_WORK/tools/fetch_checkpoint.py" \
    --root "$ROBOTWIN_WORK" --sources "$ROBOTWIN_WORK/tools/sources.json"
result=$?
set -e
printf 'exit_code=%s finished_at=%s\n' "$result" "$(date --iso-8601=seconds)"
printf '%s\n' "$result" > "$ROBOTWIN_WORK/results/checkpoint-download.exit"
exit "$result"
