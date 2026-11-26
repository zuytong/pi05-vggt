"""Retrieve only the robot and object assets needed by the two clean tasks."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

from remotezip import RemoteZip
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


OBJECTS = {"001_bottle": (13, 16), "002_bowl": (3,)}


def selected(name):
    if name.startswith("embodiments/aloha-agilex/"):
        return True
    if name in ("objects/same.json", "objects/objaverse/list.json"):
        return True
    for model, numbers in OBJECTS.items():
        if name == f"objects/{model}/points_info.json":
            return True
        for number in numbers:
            if name in (f"objects/{model}/model_data{number}.json",
                        f"objects/{model}/visual/base{number}.glb",
                        f"objects/{model}/collision/base{number}.glb"):
                return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--robotwin", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    sources = json.loads(args.sources.read_text())["huggingface"]
    files = []
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))
        for archive_name in ("objects.zip", "embodiments.zip"):
            url = f"https://huggingface.co/datasets/{sources['repo_id']}/resolve/{sources['revision']}/{archive_name}"
            with RemoteZip(url, timeout=(15, 60), session=session) as archive:
                members = [entry for entry in archive.infolist() if not entry.is_dir() and selected(entry.filename)]
                required = sum(entry.file_size for entry in members)
                if required > 1 << 30 or shutil.disk_usage(args.root).free < required + (4 << 30):
                    raise ValueError("Pilot assets exceed their extraction budget")
                for index, entry in enumerate(members):
                    relative = PurePosixPath(entry.filename)
                    if relative.is_absolute() or ".." in relative.parts or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError("Unsafe asset archive member")
                    target = args.root.joinpath(*relative.parts)
                    if target.resolve() != target.absolute():
                        raise ValueError("Asset path is redirected by a symbolic link")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    payload = archive.read(entry.filename)
                    digest = hashlib.sha256(payload).hexdigest()
                    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                        raise ValueError(f"Existing asset differs: {relative}")
                    if not target.exists():
                        target.write_bytes(payload)
                    files.append({"archive": archive_name, "path": entry.filename, "size_bytes": len(payload),
                                  "crc32": entry.CRC, "sha256": digest})
                    if index % 20 == 0:
                        print(f"{archive_name}: {index + 1}/{len(members)} selected files", flush=True)
    for folder in ("objects", "embodiments"):
        target = args.robotwin / "assets" / folder
        source = (args.root / folder).resolve()
        if not target.exists() and not target.is_symlink():
            target.symlink_to(source, target_is_directory=True)
        if target.resolve() != source:
            raise ValueError(f"Asset link does not target the pilot assets: {target}")
    report = {"revision": sources["revision"], "files": files,
              "verification": "HTTPS pinned revision, ZIP member CRC, extracted file SHA256",
              "full_archive_sha256_verified": False,
              "uncompressed_bytes": sum(value["size_bytes"] for value in files)}
    (args.root / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected_files": len(files), "uncompressed_bytes": report["uncompressed_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
