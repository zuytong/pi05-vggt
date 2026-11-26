"""Freeze trajectory splits and download the pilot's selected HDF5 members."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zlib

import h5py
import numpy as np
from remotezip import RemoteZip
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    sources = json.loads(args.sources.read_text())["huggingface"]
    protocol = json.loads(args.protocol.read_text())
    specification = protocol["data"]
    manifest = {"sources": sources, "split_seed": specification["split_seed"],
                "camera_order": specification["camera_order"], "episodes": [],
                "samples": {"train": [], "validation": []}, "reserved": {}}
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))
        for task_spec in protocol["tasks"]:
            task = task_spec["name"]
            item = next(value for value in sources["files"] if value["path"] == f"dataset/{task}/demo_clean.zip")
            url = f"https://huggingface.co/datasets/{sources['repo_id']}/resolve/{sources['revision']}/{item['path']}"
            with RemoteZip(url, timeout=(15, 60), session=session) as archive:
                available = sorted(entry.filename for entry in archive.infolist() if entry.filename.endswith(".hdf5"))
                if len(available) != specification["available_episodes_per_task"]:
                    raise ValueError("Unexpected number of task demonstrations")
                task_seed = int.from_bytes(hashlib.sha256(task.encode()).digest()[:4], "little")
                shuffled = np.random.default_rng(specification["split_seed"] ^ task_seed).permutation(available).tolist()
                train_count = specification["train_episodes_per_task"]
                validation_count = specification["validation_episodes_per_task"]
                split = {"train": shuffled[:train_count],
                         "validation": shuffled[train_count:train_count + validation_count]}
                manifest["reserved"][task] = shuffled[train_count + validation_count:]
                selected = [name for values in split.values() for name in values]
                size = sum(archive.getinfo(name).file_size for name in selected)
                if size > 2 << 30 or shutil.disk_usage(args.root).free < size + (4 << 30):
                    raise ValueError("The selected pilot data exceed the storage budget")
                for partition, members in split.items():
                    anchor_count = specification[f"pilot_{partition}_anchors_per_task"]
                    for index, name in enumerate(members):
                        entry = archive.getinfo(name)
                        path = args.root / "raw" / task / PurePosixPath(name).name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        payload = path.read_bytes() if path.exists() else None
                        if payload is None:
                            if entry.file_size > 256 << 20:
                                raise ValueError("A demonstration exceeds the sample file budget")
                            payload = archive.read(name)
                            with path.with_suffix(".part").open("wb") as stream:
                                stream.write(payload)
                            path.with_suffix(".part").replace(path)
                        if len(payload) != entry.file_size or zlib.crc32(payload) != entry.CRC:
                            raise ValueError(f"Demonstration member CRC failed: {path}")
                        digest = hashlib.sha256(payload).hexdigest()
                        with h5py.File(path) as episode:
                            frames = episode["state/left_arm_joint_states"].shape[0]
                            value = episode["instructions"][()]
                            instructions = json.loads(value.decode() if isinstance(value, bytes) else value)
                            if not isinstance(instructions, list) or not instructions or not isinstance(instructions[0], str):
                                raise ValueError("Expected an instruction list in the selected demonstration")
                            for group in ("state", "action"):
                                keys = ("left_arm_joint_states", "left_ee_joint_states",
                                        "right_arm_joint_states", "right_ee_joint_states")
                                vector = np.concatenate([episode[f"{group}/{key}"][...] for key in keys], axis=-1)
                                if vector.shape != (frames, 14) or not np.isfinite(vector).all():
                                    raise ValueError("Invalid paired arm joint vector")
                            count = anchor_count // len(members) + int(index < anchor_count % len(members))
                            anchors = np.floor((np.arange(count) + 0.5) * frames / count).astype(int) if count else []
                            for frame in anchors:
                                manifest["samples"][partition].append({
                                    "task": task, "episode": path.stem, "frame": int(frame),
                                    "path": str(path.relative_to(args.root)), "prompt": instructions[0],
                                    "teacher": f"{task}_{path.stem}_{frame:04d}.npy"})
                        manifest["episodes"].append({"task": task, "partition": partition,
                                                     "member": name, "path": str(path.relative_to(args.root)),
                                                     "frames": frames, "sha256": digest, "crc32": entry.CRC})
                        if index % 5 == 0:
                            print(f"{task} {partition}: {index + 1}/{len(members)} demonstrations", flush=True)
    for partition in ("train", "validation"):
        expected = specification[f"pilot_{partition}_anchors_per_task"] * len(protocol["tasks"])
        if len(manifest["samples"][partition]) != expected:
            raise ValueError("Pilot anchor count does not match the protocol")
    path = args.root / "manifest.json"
    path.with_suffix(".part").write_text(json.dumps(manifest, indent=2) + "\n")
    path.with_suffix(".part").replace(path)
    print(json.dumps({"episodes": len(manifest["episodes"]),
                      "anchors": {key: len(value) for key, value in manifest["samples"].items()}}), flush=True)


if __name__ == "__main__":
    main()
