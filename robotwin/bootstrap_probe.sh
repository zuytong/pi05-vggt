#!/usr/bin/env bash
set -euo pipefail

ROBOTWIN_WORK=/data/pi_robotwin_vggt
UV=/data/pi_libero/tools/uv
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mountpoint -q /data
mkdir -p "$ROBOTWIN_WORK"/{cache,logs,results,sources,data}
export UV_CACHE_DIR="$ROBOTWIN_WORK/cache/uv"
export XDG_CACHE_HOME="$ROBOTWIN_WORK/cache/xdg"
export PYTHONNOUSERSITE=1
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
if [[ ! -x "$ROBOTWIN_WORK/.venv-probe/bin/python" ]]; then
    "$UV" venv --python /usr/bin/python3.10 "$ROBOTWIN_WORK/.venv-probe"
fi
"$UV" pip install --python "$ROBOTWIN_WORK/.venv-probe/bin/python" \
    --link-mode copy --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
    -r "$SCRIPT_DIR/probe-requirements.txt"
"$ROBOTWIN_WORK/.venv-probe/bin/python" "$SCRIPT_DIR/probe_render.py" \
    --output "$ROBOTWIN_WORK/results/render_probe"
"$ROBOTWIN_WORK/.venv-probe/bin/python" "$SCRIPT_DIR/probe_render.py" \
    --shader rt --output "$ROBOTWIN_WORK/results/render_probe_rt"
"$UV" pip freeze --python "$ROBOTWIN_WORK/.venv-probe/bin/python" \
    > "$ROBOTWIN_WORK/results/probe-packages.txt"
