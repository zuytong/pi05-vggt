"""Apply the recorded renderer compatibility change to the pinned source."""

import argparse
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", str(args.robotwin), "rev-parse", "HEAD"], text=True).strip()
    if revision != "ea8b21121ebb3cd201ff5b3fe361944ac94eda3f":
        raise ValueError("Unexpected RoboTwin revision")
    original = subprocess.check_output(
        ["git", "-C", str(args.robotwin), "show", "HEAD:envs/_base_task.py"], text=True)
    old = '        sapien.render.set_ray_tracing_denoiser("oidn")'
    new = '        sapien.render.set_ray_tracing_denoiser("optix")'
    if original.count(old) != 1:
        raise ValueError("The pinned renderer call does not match")
    configured = original.replace(old, new)
    path = args.robotwin / "envs/_base_task.py"
    if path.read_text() not in (original, configured):
        raise ValueError("Refusing to replace other environment changes")
    path.write_text(configured)
    subprocess.run([sys.executable, str(args.robotwin / "scripts/update_embodiment_config_path.py")],
                   cwd=args.robotwin, check=True)
    args.output.mkdir(parents=True, exist_ok=True)
    patch = "".join(difflib.unified_diff(original.splitlines(True), configured.splitlines(True),
                                       fromfile="a/envs/_base_task.py", tofile="b/envs/_base_task.py"))
    (args.output / "runtime-optix.patch").write_text(patch)
    report = {"revision": revision, "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
              "configured_sha256": hashlib.sha256(configured.encode()).hexdigest(),
              "change": "OIDN to OptiX; same renderer configuration for all experiment groups"}
    (args.output / "runtime-patch.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
