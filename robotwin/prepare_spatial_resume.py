"""Build the bounded continuation authorized after the spatial baseline pause."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import tarfile


PREFLIGHT = r'''"""Validate the preserved baseline and downloaded data before training."""
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys

run = Path("/data/pi_robotwin_vggt/experiments/spatial_v1")
control = Path(__file__).resolve().parent
protocol = json.loads((control / "resume-protocol.json").read_text())

def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()

for name, expected in json.loads((control / "sha256.json").read_text()).items():
    if digest(control / name) != expected:
        raise ValueError("The continuation source failed its checksum")
if not protocol["user_authorized_resume"] or protocol["groups"] != ["B", "C"]:
    raise ValueError("The resumed experiment scope is not authorized")
if list(run.glob("seed*")) or (run / "resume.exit").exists():
    raise ValueError("The continuation would overwrite an existing training attempt")
if shutil.disk_usage(run).free < 6 * 1024**3:
    raise ValueError("Insufficient space for samples, targets and paired checkpoints")
with socket.socket() as check:
    check.bind(("127.0.0.1", 8020))
sessions = subprocess.run(["tmux", "list-sessions", "-F", "#{session_name}"], capture_output=True, text=True)
active = [name for name in sessions.stdout.splitlines() if name.startswith("robotwin_spatial")]
if active:
    raise ValueError("A spatial experiment worker is already active")
subprocess.run([sys.executable, str(run / "tools/verify_spatial.py"), "--run", str(run), "--mode", "gate"], check=True)
gate = json.loads((run / "baseline-gate.json").read_text())
if not gate["passed"] or not gate["proceed_to_training"]:
    raise ValueError("The original baseline does not permit training")
if (run / "data-recovery.exit").read_text().strip() != "0":
    raise ValueError("The preserved dataset download did not complete")
archives = json.loads((run / "data/archive-verification.json").read_text())
if not archives["passed"] or len(archives["files"]) != 2:
    raise ValueError("The dataset archive report is incomplete")
for item in archives["files"]:
    path = Path(item["local_path"])
    if path.stat().st_size != item["size_bytes"] or digest(path) != item["sha256"]:
        raise ValueError("A preserved dataset archive failed its full checksum")
manifest = json.loads((run / "data/manifest.json").read_text())
if len(manifest["episodes"]) != 60 or len(manifest["samples"]["train"]) != 200 or len(manifest["samples"]["validation"]) != 40:
    raise ValueError("The preserved data scope changed")
for item in manifest["episodes"]:
    if digest(run / "data" / item["path"]) != item["sha256"]:
        raise ValueError("A preserved demonstration failed its checksum")
teacher_input = subprocess.run(["/data/pi_vggt_sf/.venv-vggt/bin/python", str(control / "verify_teacher_input.py"),
                                "--run", str(run)], check=True, capture_output=True, text=True)
teacher_input_verification = json.loads(teacher_input.stdout)
if not teacher_input_verification["passed"]:
    raise ValueError("The teacher image input path did not pass verification")
spec = importlib.util.spec_from_file_location("frozen_spatial_verifier", run / "tools/verify_spatial.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)
catalog = json.loads((run / "cases/cases.json").read_text())
rows = verifier.records(run / "eval-A", {(x["task"], x["environment_seed"]): x for x in catalog["cases"]})
retained = [run / "protocol.json", run / "cases/cases.json", run / "eval-A/episodes.jsonl", run / "eval-A/verification.json",
            run / "data/manifest.json", run / "inputs/model-spec.json", run / "stop-after-A.request.json"]
result = {"passed": True, "verified_at": datetime.now().astimezone().isoformat(),
          "user_authorized_resume": True, "previous_guard_failed": True,
          "pause_guard_error": "A named session is running an unexpected command",
          "pause_guard_confirmation_missing": not (run / "pause-verification.json").exists(),
          "no_training_started_before_resume": True, "no_active_spatial_workers": True,
          "baseline_episodes_verified": len(rows), "baseline_successes": sum(x["success"] for x in rows.values()),
          "baseline_by_task": gate["successes"], "dataset_archives_verified": 2, "demonstrations_verified": 60,
          "teacher_input_verification": teacher_input_verification,
          "free_data_bytes": shutil.disk_usage(run).free,
          "retained_sha256": {str(p.relative_to(run)): digest(p) for p in retained},
          "scope": protocol}
(control / "pre-resume-verification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
'''


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("The reviewed experiment launcher no longer matches")
    return text.replace(before, after)


def main():
    source = Path(__file__).resolve().parent
    stage = source.parents[1] / "tmp/spatial_v1_resume_20261123"
    stage.mkdir(parents=True, exist_ok=True)
    started = datetime.fromisoformat("2026-11-21T22:47:01+08:00")
    stopped = datetime.fromisoformat("2026-11-21T23:27:55+08:00")
    prior_seconds = int((stopped - started).total_seconds())
    remaining = 14400 - prior_seconds
    text = (source / "run_spatial_v1.sh").read_text()
    text = replace_once(text, 'source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)',
                        'source_dir="$run/tools"\ncontrol="$run/resume-20261123"')
    begin = text.index('"$probe_python" - "$source_dir" "$run" "$root" <<\'PY\'')
    end = text.index('\nfinish() {', begin)
    check = '''"$probe_python" - "$control/pre-resume-verification.json" <<'PY'
import json
from pathlib import Path
import sys
verification = json.loads(Path(sys.argv[1]).read_text())
if not verification["passed"] or not verification["user_authorized_resume"]:
    raise ValueError("The preserved experiment has not passed its resumption checks")
PY
'''
    text = text[:begin] + check + text[end:]
    text = replace_once(text, '> "$run/spatial.exit"', '> "$run/resume.exit"')
    text = replace_once(text, 'stopped_exit_%s', 'resume_stopped_exit_%s')
    begin = text.index('status preparing_data_and_diagnosing_common_failure')
    end = text.index('"$probe_python" -u export_samples.py', begin)
    text = text[:begin] + 'status exporting_verified_preserved_data\n' + text[end:]
    text = replace_once(text, '14400 - SECONDS + budget_started', f'{remaining} - SECONDS + budget_started')
    text = replace_once(text, '\nstatus complete\n', '\nstatus complete_after_user_resume\n')
    proxy_begin = text.index('export http_proxy=')
    proxy_end = text.index('export XLA_PYTHON_CLIENT_PREALLOCATE=', proxy_begin)
    text = text[:proxy_begin] + 'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy\n' + text[proxy_end:]
    protocol = {"user_authorized_resume": True, "authorization_date": "2026-11-23",
                "instruction": "Continue the subsequent experiments",
                "groups": ["B", "C"], "training_seeds": [42, 43], "updates_per_group_per_seed": 500,
                "new_evaluation_episodes": 80, "strategy_seed": 0,
                "reuse_baseline_and_frozen_cases": True, "change_frozen_model_or_data_processing": False,
                "download_additional_data": False, "run_D_or_search_hyperparameters": False,
                "previous_started_at": started.isoformat(), "previous_stopped_at": stopped.isoformat(),
                "previous_execution_seconds": prior_seconds, "remaining_execution_seconds": remaining,
                "budget_rule": "The original four-hour compute allowance excludes the user-requested pause",
                "technical_error": "Stop and preserve completed artifacts; do not replace cases"}
    (stage / "run_spatial_after_pause.sh").write_bytes(text.encode())
    (stage / "preflight_resume.py").write_bytes(PREFLIGHT.encode())
    (stage / "verify_teacher_input.py").write_bytes((source / "verify_teacher_input.py").read_bytes())
    (stage / "resume-protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    hashes = {name: hashlib.sha256((stage / name).read_bytes()).hexdigest()
              for name in ("run_spatial_after_pause.sh", "preflight_resume.py", "verify_teacher_input.py", "resume-protocol.json")}
    (stage / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    archive = stage.parent / "spatial_v1_resume_20261123.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        for name in (*hashes, "sha256.json"):
            output.add(stage / name, arcname=name)
    print(json.dumps({"archive": str(archive), "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                      "remaining_execution_seconds": remaining}))


if __name__ == "__main__":
    main()
