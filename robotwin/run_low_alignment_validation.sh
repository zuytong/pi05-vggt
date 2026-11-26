#!/usr/bin/env bash
set -euo pipefail

root=/data/pi_robotwin_vggt
run="$root/experiments/spatial_low_alignment_v1"
reference="$root/experiments/spatial_v1"
diagnostics="$root/experiments/spatial_diagnostics_v1"
exec 9> "$root/experiments/followup.lock"
flock -n 9
source "$HOME/pi_libero_env.sh"
source "$reference/tools/runtime_env.sh"
export PYTHONPATH="$root/overlay:$reference/tools:$diagnostics/tools:$run/tools"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
export NO_PROXY=127.0.0.1,localhost,::1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
policy_python=/data/pi_libero/openpi/.venv/bin/python
probe_python="$root/.venv-probe/bin/python"

finish() {
    local code=$?
    printf '%s\n' "$code" > "$run/validation.exit"
    if ((code != 0)); then
        printf '%s stopped_exit_%s\n' "$(date --iso-8601=seconds)" "$code" > "$run/status.txt"
    fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for seed in 42 43; do
    printf '%s training_low_weight_seed_%s\n' "$(date --iso-8601=seconds)" "$seed" | tee "$run/status.txt"
    "$policy_python" -u "$run/tools/train_low_alignment.py" --model-spec "$reference/inputs/model-spec.json" \
        --dataset "$reference/data" --output "$run/seed$seed/train-C" --group C --steps 500 --seed "$seed" \
        > "$run/logs/train-$seed.log" 2>&1
    "$probe_python" - "$reference" "$run" "$seed" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
reference,run = map(Path,sys.argv[1:3])
seed = int(sys.argv[3])
folder = run/f"seed{seed}/train-C"
current = json.loads((folder/"verification.json").read_text())
previous = json.loads((reference/f"seed{seed}/train-C/verification.json").read_text())
fields = ("initial_adapter_sha256","initial_projector_sha256","frozen_sha256","order_sha256","sample_sequence_sha256","dataset_manifest_sha256","seed","steps")
if not current["passed"] or not current["frozen_unchanged"] or any(current[k] != previous[k] for k in fields):
    raise ValueError("The lower-weight training changed another controlled input")
if not current["alignment_student_gradient"] > 0:
    raise ValueError("The lower-weight auxiliary objective did not reach the student")
current["alignment_weight"] = 0.01
current["checkpoint_retention"] = "Fixed final update only"
current["final_checkpoint_sha256"] = hashlib.sha256((folder/"adapters_0500.npz").read_bytes()).hexdigest()
(folder/"verification.json").write_text(json.dumps(current,indent=2)+"\n")
PY
done
printf '%s reevaluating_all_validation_conditions\n' "$(date --iso-8601=seconds)" | tee "$run/status.txt"
"$policy_python" -u "$run/tools/reevaluate_alignment_validation.py" --reference "$reference" --run "$run" \
    > "$run/logs/validation-comparison.log" 2>&1
printf '%s complete\n' "$(date --iso-8601=seconds)" | tee "$run/status.txt"
