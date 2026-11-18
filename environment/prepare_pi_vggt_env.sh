#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_vggt_sf
mountpoint -q /data
test "$(findmnt -n -o SOURCE --target /data)" != "$(findmnt -n -o SOURCE /)"
test "$(realpath "$root")" = "$root"
test -w "$root"
mkdir -p "$root"/{tmp,cache/wheels,logs}
export TMPDIR="$root/tmp"
export HF_HOME="$root/cache/huggingface"
export PIP_NO_CACHE_DIR=1

python3 -m venv "$root/.venv-vggt"
python="$root/.venv-vggt/bin/python"
if compgen -G "$root/cache/wheels/torch-2.7.1+cu128-*.whl" >/dev/null &&
   compgen -G "$root/cache/wheels/torchvision-0.22.1+cu128-*.whl" >/dev/null; then
    "$python" -m pip --disable-pip-version-check install --retries 2 --timeout 45 \
        --index-url https://download.pytorch.org/whl/cu128 "$root/cache/wheels/"*.whl
else
    "$python" -m pip --disable-pip-version-check install --retries 2 --timeout 45 \
        --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1
fi
"$python" -m pip --disable-pip-version-check install --retries 2 --timeout 45 --find-links "$root/cache/wheels" \
    numpy==1.26.4 pillow==11.2.1 einops==0.8.1 huggingface-hub==0.32.3 safetensors==0.5.3 pyarrow==20.0.0
"$python" -m pip check
"$python" - <<'PY'
import json
import torch

assert torch.cuda.is_available()
x = torch.eye(8, device="cuda", dtype=torch.bfloat16)
y = x @ x
torch.cuda.synchronize()
assert torch.equal(x, y)
print(json.dumps({"status": "passed", "torch": torch.__version__, "cuda": torch.version.cuda,
                  "device": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability()}))
PY
"$python" -m pip freeze > "$root/logs/vggt-packages.txt"
printf 'VGGT_ENV_READY\n'
