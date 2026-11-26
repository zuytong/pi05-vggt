"""Validate the preserved baseline and downloaded data before training."""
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
          "free_data_bytes": shutil.disk_usage(run).free,
          "retained_sha256": {str(p.relative_to(run)): digest(p) for p in retained},
          "scope": protocol}
(control / "pre-resume-verification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
