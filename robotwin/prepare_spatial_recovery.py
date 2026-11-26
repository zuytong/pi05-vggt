"""Build a continuation that preserves completed evaluations and frozen inputs."""

import hashlib
import json
from pathlib import Path
import tarfile


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("The reviewed execution script no longer matches")
    return text.replace(old, new)


def main():
    source = Path(__file__).resolve().parent
    stage = source.parents[1] / "tmp/spatial_v1_recovery"
    stage.mkdir(parents=True, exist_ok=True)
    text = (source / "run_spatial_v1.sh").read_text()
    text = change(text, 'source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)', 'source_dir="$run/tools"')
    text = change(text, 'flock -n 9', 'flock 9')
    text = change(text, 'budget_started=$SECONDS', '''elapsed=$("$probe_python" -c 'from datetime import datetime; print(int((datetime.now().astimezone()-datetime.fromisoformat("2026-11-21T22:47:01+08:00")).total_seconds()))')
budget_started=$((SECONDS - elapsed))''')
    begin = text.index('"$probe_python" - "$source_dir" "$run" "$root" <<\'PY\'')
    end = text.index('\nfinish() {', begin)
    text = text[:begin] + 'test -d "$run/tools"\n' + text[end:]
    text = change(text, '> "$run/spatial.exit"', '> "$run/completion.exit"')
    begin = text.index('status preparing_data_and_diagnosing_common_failure')
    end = text.index('"$probe_python" -u export_samples.py', begin)
    continuation = '''until [[ -f "$run/spatial.exit" ]]; do sleep 5; done
if [[ "$(cat "$run/spatial.exit")" = 0 ]]; then exit 0; fi
test "$(cat "$run/spatial.exit")" = 1
"$probe_python" - "$run" <<'PY'
import json
from pathlib import Path
import sys
run=Path(sys.argv[1])
gate=json.loads((run/"baseline-gate.json").read_text())
if not gate["passed"] or not gate["proceed_to_training"]:
    raise ValueError("No approved baseline gate is available")
original=(run.parent/"spatial_v1.launch.log").read_text()
if " finishing_training_data" not in original:
    raise ValueError("The original process stopped before the failed download dependency")
if "IncompleteRead" not in (run/"logs/prepare-data.log").read_text():
    raise ValueError("The original data failure is not the reviewed connection interruption")
PY
status waiting_for_verified_data_recovery
until [[ -f "$run/data-recovery.exit" ]]; do sleep 5; done
test "$(cat "$run/data-recovery.exit")" = 0
"$probe_python" verify_spatial.py --run "$run" --mode gate > "$run/logs/baseline-gate-recovery.log" 2>&1
status finishing_training_data_after_network_recovery
'''
    text = text[:begin] + continuation + text[end:]
    text = change(text, '\nstatus complete\n', '\nstatus complete_after_data_recovery\n')
    payload = text.encode()
    (stage / "resume_spatial_v1.sh").write_bytes(payload)
    (stage / "retry_spatial_data.sh").write_bytes((source / "retry_spatial_data.sh").read_bytes().replace(b"\r\n", b"\n"))
    protocol = {"original_started_at": "2026-11-21T22:47:01+08:00", "original_execution_limit_seconds":14400,
                "reason":"IncompleteRead while retrieving a ZIP member; 21 completed HDF5 files preserved",
                "data_attempts":3,"seconds_per_attempt":1200,"rerun_diagnostic":False,"rerun_baseline":False,
                "change_model_or_data_split":False,
                "continuation_gate":"Original baseline passed, original process exited at the failed data dependency, and the same dataset download completed"}
    (stage / "recovery-protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.iterdir() if p.is_file() and p.name != "sha256.json"}
    (stage / "sha256.json").write_text(json.dumps(hashes,indent=2)+"\n")
    archive = stage.parent / "spatial_v1_recovery.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        for name in [*hashes,"sha256.json"]:
            tar.add(stage/name,arcname=name)
    print(json.dumps({"archive":str(archive),"sha256":hashlib.sha256(archive.read_bytes()).hexdigest()}))


if __name__=="__main__":
    main()
