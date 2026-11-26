"""Download the pinned official checkpoint and inventory the verified archive."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import threading
import time

import requests


def download_ranges(url, partial, expected, chunk_bytes=64 << 20):
    marker = partial.with_suffix(partial.suffix + ".ranges.json")
    identity = {"size_bytes": expected["size_bytes"], "sha256": expected["sha256"],
                "chunk_bytes": chunk_bytes}
    completed = set()
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["identity"] != identity or not partial.exists() or partial.stat().st_size != expected["size_bytes"]:
            raise ValueError("Saved ranges do not match the pinned checkpoint")
        completed = set(saved["completed"])
    else:
        with partial.open("wb") as stream:
            stream.truncate(expected["size_bytes"])
    count = (expected["size_bytes"] + chunk_bytes - 1) // chunk_bytes
    if any(not isinstance(index, int) or not 0 <= index < count for index in completed):
        raise ValueError("Invalid saved checkpoint range index")
    lock = threading.Lock()
    cancelled = threading.Event()

    def persist():
        temporary = marker.with_suffix(marker.suffix + ".part")
        temporary.write_text(json.dumps({"identity": identity, "completed": sorted(completed)}) + "\n")
        temporary.replace(marker)

    persist()

    def fetch(index):
        if cancelled.is_set():
            return
        start = index * chunk_bytes
        end = min(expected["size_bytes"], start + chunk_bytes) - 1
        offset = start
        with partial.open("r+b") as stream, requests.Session() as session:
            for attempt in range(5):
                try:
                    headers = {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
                    with session.get(url, headers=headers, stream=True, timeout=(15, 60)) as response:
                        response.raise_for_status()
                        wanted = f"bytes {offset}-{end}/{expected['size_bytes']}"
                        if response.status_code != 206 or response.headers.get("Content-Range") != wanted:
                            raise ValueError("The server returned an unexpected checkpoint range")
                        if response.headers.get("Content-Encoding", "identity") != "identity":
                            raise ValueError("Encoded HTTP response cannot be resumed by byte position")
                        stream.seek(offset)
                        for block in response.iter_content(1 << 20):
                            if cancelled.is_set():
                                raise RuntimeError("Checkpoint transfer cancelled after another range failed")
                            if offset + len(block) > end + 1:
                                raise ValueError("Checkpoint range exceeded its expected boundary")
                            stream.write(block)
                            offset += len(block)
                    if offset != end + 1:
                        raise requests.ConnectionError("Incomplete checkpoint range")
                    break
                except requests.RequestException as error:
                    if offset == end + 1:
                        break
                    if attempt == 4:
                        raise RuntimeError(f"Checkpoint range {index} failed: {type(error).__name__}") from None
                    time.sleep(2)
            stream.flush()
            os.fsync(stream.fileno())
            with lock:
                completed.add(index)
                persist()
                received = sum(min(chunk_bytes, expected["size_bytes"] - value * chunk_bytes) for value in completed)
                print(json.dumps({"status": "transferring", "received_bytes": received,
                                  "expected_bytes": expected["size_bytes"], "complete_ranges": len(completed)}), flush=True)

    remaining = [index for index in range(count) if index not in completed]
    print(json.dumps({"status": "resuming", "complete_ranges": len(completed), "total_ranges": count}), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch, index) for index in remaining]
        try:
            for future in concurrent.futures.as_completed(futures):
                future.result()
        except BaseException:
            cancelled.set()
            for future in futures:
                future.cancel()
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    sources = json.loads(args.sources.read_text())["huggingface"]
    item = next(value for value in sources["files"] if value["path"].startswith("cotrain_ckpt/"))
    # Reserve room for one unpacked policy without removing existing experiments.
    download_root = args.root / "weights"
    allocated = sum(path.stat().st_blocks * 512 for path in download_root.rglob("*") if path.is_file())
    required = max(0, item["size_bytes"] - allocated) + (20 << 30) + (4 << 30)
    if shutil.disk_usage(args.root).free < required:
        raise ValueError("Insufficient free space for the checkpoint and extraction reserve")
    started = time.perf_counter()
    print(json.dumps({"status": "downloading", "file": item, "revision": sources["revision"]}), flush=True)
    path = download_root / PurePosixPath(item["path"]).name
    destination = path
    download_root.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_suffix(path.suffix + ".part")
        url = f"https://huggingface.co/datasets/{sources['repo_id']}/resolve/{sources['revision']}/{item['path']}"
        download_ranges(url, partial, item)
        path = partial
    if path.stat().st_size != item["size_bytes"]:
        raise ValueError("Checkpoint size does not match the pinned manifest")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != item["sha256"]:
        raise ValueError("Checkpoint SHA256 does not match the official LFS object")
    if path != destination:
        path.replace(destination)
        path = destination
    members = []
    small_assets = {}
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            name = PurePosixPath(entry.name)
            if name.is_absolute() or ".." in name.parts or not (entry.isfile() or entry.isdir()):
                raise ValueError("Unsafe checkpoint archive member")
            members.append({"name": entry.name, "size": entry.size})
            if entry.isfile() and entry.size < 1 << 20 and (
                "norm_stats" in entry.name or entry.name.endswith(("config.json", "config.yaml"))
            ):
                small_assets[entry.name] = archive.extractfile(entry).read().decode("utf-8")
    checkpoint_numbers = sorted({int(part) for entry in members for part in PurePosixPath(entry["name"]).parts
                                 if part.isdigit()})
    report = {
        "status": "verified", "archive": str(path), "revision": sources["revision"],
        "sha256": digest.hexdigest(), "size_bytes": path.stat().st_size,
        "seconds": time.perf_counter() - started, "checkpoint_numbers": checkpoint_numbers,
        "uncompressed_bytes": sum(x["size"] for x in members),
        "members": members, "small_assets": small_assets,
        "extracted": False,
    }
    (args.root / "results/checkpoint-inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in ("members", "small_assets")}), flush=True)


if __name__ == "__main__":
    main()
