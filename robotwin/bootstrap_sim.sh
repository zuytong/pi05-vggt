#!/usr/bin/env bash
set -euo pipefail

ROBOTWIN_WORK=/data/pi_robotwin_vggt
UV=/data/pi_libero/tools/uv
SIM="$ROBOTWIN_WORK/.venv-sim"
mountpoint -q /data
mkdir -p "$ROBOTWIN_WORK"/{cache/uv,cache/torch_extensions,cache/cuda,tmp,results}
export UV_CACHE_DIR="$ROBOTWIN_WORK/cache/uv"
export XDG_CACHE_HOME="$ROBOTWIN_WORK/cache/xdg"
export TMPDIR="$ROBOTWIN_WORK/tmp"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0
export TORCH_EXTENSIONS_DIR="$ROBOTWIN_WORK/cache/torch_extensions"
export CUDA_CACHE_PATH="$ROBOTWIN_WORK/cache/cuda"
export MAX_JOBS=2
export PYTHONNOUSERSITE=1
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
if [[ ! -x "$SIM/bin/python" ]]; then
    "$UV" venv --python /usr/bin/python3.10 "$SIM"
fi
# Reuse the installed CUDA PyTorch stack without modifying its environment.
printf '%s\n' /data/pi_vggt_sf/.venv-vggt/lib/python3.10/site-packages \
    > "$SIM/lib/python3.10/site-packages/shared_torch.pth"
"$SIM/bin/python" -c 'import torch; assert torch.__version__ == "2.7.1+cu128"; assert torch.cuda.is_available()'
"$UV" pip install --python "$SIM/bin/python" --link-mode copy \
    --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
    -r "$ROBOTWIN_WORK/tools/sim-requirements.txt"
"$UV" pip install --python "$SIM/bin/python" --no-deps --no-build-isolation \
    -e "$ROBOTWIN_WORK/sources/RoboTwin/XPolicyLab"
source "$HOME/pi_vggt_proxy_env.sh"
CUROBO="$ROBOTWIN_WORK/sources/curobo"
if [[ ! -d "$CUROBO/.git" ]]; then
    git init -q "$CUROBO"
    git -C "$CUROBO" remote add origin https://github.com/NVlabs/curobo.git
fi
if ! git -C "$CUROBO" cat-file -e d64c4b005459db10c5dd867d8b30a87d5bda9bdb^{commit} 2>/dev/null; then
    timeout 240 git -C "$CUROBO" fetch --depth 1 origin d64c4b005459db10c5dd867d8b30a87d5bda9bdb
fi
git -C "$CUROBO" checkout --detach d64c4b005459db10c5dd867d8b30a87d5bda9bdb
"$UV" pip install --python "$SIM/bin/python" --no-deps --no-build-isolation -e "$CUROBO"
"$SIM/bin/python" - <<'PY'
import json
from pathlib import Path
import mplib
import sapien.core
import torch
from curobo.wrap.reacher.motion_gen import MotionGen

path = Path(mplib.__file__).parent / "planner.py"
source = path.read_text()
old = "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:"
new = "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:"
if source.count(old) == 1:
    path.write_text(source.replace(old, new))
elif new not in source:
    raise ValueError("The expected official mplib compatibility patch does not match")
report = {"imports_passed": True, "torch": torch.__version__, "cuda": torch.version.cuda,
          "torch_location": torch.__file__, "curobo_revision": "d64c4b005459db10c5dd867d8b30a87d5bda9bdb",
          "scope": "runtime imports only; task setup and expert planning still require verification"}
Path("/data/pi_robotwin_vggt/results/sim-runtime.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
PY
"$UV" pip freeze --python "$SIM/bin/python" > "$ROBOTWIN_WORK/results/sim-packages.txt"
