"""Collect the approved B/D training replication and prepare its review report."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from string import Template

from collect_position_results import digest, download, remote


REMOTE = "/data/pi_vggt_sf/experiments/long_train43_bd"
ARCHIVE = "/data/pi_vggt_sf/backups/long-train43-bd-20261118.tar.gz"


def probe():
    source = """
import json
from pathlib import Path
p = Path('/data/pi_vggt_sf/experiments/long_train43_bd')
counts, steps = {}, {}
for group in ('B', 'D'):
    path = p / f'logs/train-{group}.log'
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{')] if path.exists() else []
    steps[group] = max((row.get('step', 0) for row in rows), default=0)
    for seed in (0, 1):
        path = p / f'eval-seed{seed}-{group}/episodes.jsonl'
        counts[f'seed{seed}-{group}'] = len(path.read_text().splitlines()) if path.exists() else 0
exit_path = p / 'logs/run.exit'
print(json.dumps({'exit_code': int(exit_path.read_text()) if exit_path.exists() else None,
                  'training_steps': steps, 'episodes': counts}))
"""
    return json.loads(remote("python3 -c " + shlex.quote(source)))


def render_report(repo, result, target):
    old = json.loads((repo / "results/long/position/three-group-analysis.json").read_text())
    pooled = result["pooled"]
    lower, upper = pooled["initial_state_bootstrap_95_pp"]
    training_rows = []
    for seed in (0, 1):
        training_rows.append(f"| 42 | {seed} | {old['successes']['B'][str(seed)]}/500 | {old['successes']['D'][str(seed)]}/500 | {old['comparisons']['D-B']['by_policy_seed'][str(seed)]['delta_pp']:+.1f} |")
    for seed, row in result["by_policy_seed"].items():
        training_rows.append(f"| 43 | {seed} | {row['B_successes']}/500 | {row['D_successes']}/500 | {row['delta_pp']:+.1f} |")
    task_rows = []
    for task in range(10):
        a, b = (result["by_policy_seed"][str(seed)]["tasks"][str(task)] for seed in (0, 1))
        delta = a["D_successes"] + b["D_successes"] - a["B_successes"] - b["B_successes"]
        task_rows.append(f"| {task:02d} - {a['prompt']} | {a['B_successes']} | {a['D_successes']} | {b['B_successes']} | {b['D_successes']} | {delta:+d} |")
    template = Template((repo / "templates/bd_repeat_report.md").read_text(encoding="utf-8"))
    target.write_text(template.substitute(
        collected_at=datetime.now().astimezone().isoformat(),
        B_successes=pooled["B_successes"], D_successes=pooled["D_successes"],
        delta_pp=f"{pooled['delta_pp']:+.1f}", lower=f"{lower:+.1f}", upper=f"{upper:+.1f}",
        training_rows="\n".join(training_rows), task_rows="\n".join(task_rows)), encoding="utf-8")


def collect(repo, backup):
    output = repo / "results/long/train43_bd"
    members = ["training-B", "training-D", "logs", "position.npy", "position.verification.json",
               "weights.sha256", "sources.sha256", "inputs.sha256", "experiment-configuration.json",
               "paired-training-verification.json", "bd-two-seed-comparison.json",
               "train_goal.py", "prepare_data.py", "serve_goal.py", "evaluate_goal.py",
               "compare_goal.py", "compare_bd_repeat.py", "verify_bd_training.py", "run_long_train43_bd.sh"]
    members += [f"eval-seed{seed}-{group}" for seed in (0, 1) for group in ("B", "D")]
    command = (
        f"set -eu; cd {REMOTE}; test \"$(cat logs/run.exit)\" = 0; "
        "sha256sum -c weights.sha256; sha256sum -c inputs.sha256; sha256sum -c sources.sha256; "
        "mkdir -p /data/pi_vggt_sf/backups; "
        f"if ! test -f {ARCHIVE}; then tar --dereference -czf {ARCHIVE}.part "
        + " ".join(shlex.quote(name) for name in members)
        + f"; mv {ARCHIVE}.part {ARCHIVE}; fi; sha256sum {ARCHIVE} "
        + "training-B/adapters_1000.npz training-D/adapters_1000.npz position.npy"
    )
    lines = remote(command, timeout=1200).splitlines()
    hashes = {row.split(maxsplit=1)[1].strip(): row.split()[0] for row in lines
              if len(row.split()) == 2 and len(row.split()[0]) == 64}
    archive = backup / Path(ARCHIVE).name
    download(ARCHIVE, archive)
    assert digest(archive) == hashes[ARCHIVE]
    mapping = {name: name for name in ("bd-two-seed-comparison.json", "paired-training-verification.json", "weights.sha256", "sources.sha256")}
    mapping["logs/run.exit"] = "run.exit"
    for group in ("B", "D"):
        mapping[f"training-{group}/verification.json"] = f"training-{group}/verification.json"
        mapping[f"logs/train-{group}.log"] = f"training-{group}/train.log"
        for seed in (0, 1):
            for name in ("episodes.jsonl", "elapsed.json"):
                mapping[f"eval-seed{seed}-{group}/{name}"] = f"{group}-seed{seed}/{name}"
    embedded, extracted, videos = {}, set(), set()
    keys = ("training-B/adapters_1000.npz", "training-D/adapters_1000.npz", "position.npy")
    with tarfile.open(archive, "r:gz") as stream:
        for member in stream:
            if member.name in mapping:
                assert member.isfile()
                target = output / mapping[member.name]
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                extracted.add(member.name)
            if member.name in keys:
                assert member.isfile()
                with stream.extractfile(member) as source:
                    embedded[member.name] = hashlib.file_digest(source, "sha256").hexdigest()
            if member.name.endswith(".mp4") and member.name.startswith("eval-seed"):
                assert member.isfile() and member.name not in videos
                videos.add(member.name)
    assert extracted == set(mapping)
    assert embedded == {key: hashes[key] for key in keys}
    expected_videos = set()
    scratch = repo.parent / "tmp/train43-bd-local-verification"
    for group in ("B", "D"):
        for seed in (0, 1):
            folder = scratch / f"eval-seed{seed}-{group}"
            folder.mkdir(parents=True, exist_ok=True)
            source = output / f"{group}-seed{seed}/episodes.jsonl"
            shutil.copyfile(source, folder / "episodes.jsonl")
            for line in source.read_text().splitlines():
                row = json.loads(line)
                outcome = "success" if row["success"] else "failure"
                expected_videos.add(f"eval-seed{seed}-{group}/task{row['task_id']:02d}_init{row['initial_state']:02d}_{outcome}.mp4")
    assert videos == expected_videos and len(videos) == 2000
    result = json.loads((output / "bd-two-seed-comparison.json").read_text())
    local = scratch / "comparison.json"
    subprocess.run([sys.executable, str(repo / "compare_bd_repeat.py"), str(scratch), str(local)], check=True)
    assert result == json.loads(local.read_text())
    verification = {"status": "passed", "collected_at": datetime.now().astimezone().isoformat(),
                    "server_exit_code": 0, "archive": str(archive), "archive_sha256": digest(archive),
                    "embedded_sha256": embedded, "archived_videos_matched_to_logs": len(videos),
                    "local_recomputation_identical": True}
    for path in (output / "collection-verification.json", backup / "verification.json"):
        path.write_text(json.dumps(verification, indent=2) + "\n")
    (backup / "README.md").write_text(
        "# B/D training-seed-43 incremental backup\n\n"
        "Restore VGGT_Backup_20261117 and the pi05 baseline migration backup first. "
        "Create /data/pi_vggt_sf/experiments/long_train43_bd and unpack this archive there. "
        "Link data, formal, and overlay to the matching entries under ../long_v1. "
        "The position table is included as a regular file. The archive includes both B/D checkpoints, "
        "2,000 videos, logs, code, and comparisons. Keep the earlier training-seed-42 position backup "
        "for comparison. verification.json contains the checked SHA-256 values.\n", encoding="utf-8")
    render_report(repo, result, output / "LIBERO-Long_BD_training_seed43_report.md")
    return verification


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    backup = repo.parent / "VGGT_Backup_20261118_train43_BD"
    backup.mkdir(exist_ok=True)
    status_file = backup / "collection-status.json"
    if args.probe:
        print(json.dumps(probe()), flush=True)
        return
    deadline = time.monotonic() + 10 * 3600
    while time.monotonic() < deadline:
        try:
            status = {**probe(), "checked_at": datetime.now().astimezone().isoformat()}
            status_file.write_text(json.dumps(status, indent=2) + "\n")
            print(json.dumps(status), flush=True)
            if status["exit_code"] is not None:
                if status["exit_code"] != 0:
                    raise ValueError(f"Server replication failed: {status}")
                verification = collect(repo, backup)
                status_file.write_text(json.dumps({"collection": "completed", **verification}, indent=2) + "\n")
                print(json.dumps(verification), flush=True)
                return
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            status_file.write_text(json.dumps({"collection": "retrying", "error": str(error)}) + "\n")
            print(f"Retrying: {error}", flush=True)
            if not args.wait:
                raise
        except Exception as error:
            status_file.write_text(json.dumps({"collection": "failed", "error": str(error)}) + "\n")
            raise
        if not args.wait:
            return
        time.sleep(30)
    status_file.write_text(json.dumps({"collection": "timed_out"}) + "\n")


if __name__ == "__main__":
    main()
