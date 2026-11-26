"""Extract one verified policy checkpoint and its normalization assets."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads((args.root / "results/checkpoint-inventory.json").read_text())
    if inventory["status"] != "verified":
        raise ValueError("The complete checkpoint archive has not been verified")
    candidates = set()
    for entry in inventory["members"]:
        parts = PurePosixPath(entry["name"]).parts
        if "params" in parts:
            index = parts.index("params")
            if index and parts[index - 1].isdigit():
                candidates.add("/".join(parts[:index]))
    if not candidates:
        raise ValueError("No numbered policy checkpoint in the archive")
    prefix = max(candidates, key=lambda name: int(PurePosixPath(name).name))
    step = int(PurePosixPath(prefix).name)
    parent = str(PurePosixPath(prefix).parent)
    own_assets = any(value["name"].startswith(prefix + "/assets/") for value in inventory["members"])

    def relative(name):
        if name.startswith(prefix + "/params/") or name == prefix + "/params":
            return name[len(prefix) + 1:]
        asset_prefix = prefix if own_assets else parent
        if name.startswith(asset_prefix + "/assets/"):
            return name[len(asset_prefix) + 1:]
        return None

    selected = [entry for entry in inventory["members"] if relative(entry["name"]) is not None]
    required = sum(entry["size"] for entry in selected)
    if required > 20 << 30 or shutil.disk_usage(args.root).free < required + (4 << 30):
        raise ValueError("Selected policy exceeds the extraction budget")
    target = args.root / "checkpoints" / str(step)
    if target.exists():
        raise FileExistsError("Refusing to overwrite an extracted checkpoint")
    stage = target.with_name(target.name + ".staging")
    stage.mkdir(parents=True)
    records = []
    with tarfile.open(inventory["archive"], "r|gz") as archive:
        for entry in archive:
            name = relative(entry.name)
            if name is None:
                continue
            parts = PurePosixPath(name)
            if parts.is_absolute() or ".." in parts.parts or not (entry.isfile() or entry.isdir()):
                raise ValueError("Unsafe policy archive entry")
            destination = stage.joinpath(*parts.parts)
            if entry.isdir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            copied = 0
            with archive.extractfile(entry) as source, destination.open("xb") as output:
                for block in iter(lambda: source.read(8 << 20), b""):
                    output.write(block)
                    digest.update(block)
                    copied += len(block)
            if copied != entry.size:
                raise ValueError("Incomplete extracted policy file")
            records.append({"path": name, "size_bytes": copied, "sha256": digest.hexdigest()})
    norm_stats = sorted(str(path.relative_to(stage)) for path in stage.glob("assets/**/norm_stats.json"))
    if not norm_stats or not (stage / "params/_METADATA").is_file():
        raise ValueError("Extracted policy is missing parameters or normalization assets")
    stage.rename(target)
    report = {"passed": True, "checkpoint": str(target), "step": step, "archive_prefix": prefix,
              "archive_sha256": inventory["sha256"], "bytes": required,
              "norm_stats_files": norm_stats, "files": records}
    (args.root / "results/extracted-checkpoint.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "files"}), flush=True)


if __name__ == "__main__":
    main()
