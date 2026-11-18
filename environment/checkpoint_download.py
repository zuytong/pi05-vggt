"""Verify and repair the official pi05_libero checkpoint without replacing valid files."""

import argparse
import base64
import concurrent.futures
import datetime
import json
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import time
from urllib.parse import quote

from filelock import FileLock
import google_crc32c
import requests


BUCKET = "openpi-assets"
PREFIX = "checkpoints/pi05_libero/"
API = "https://storage.googleapis.com/storage/v1/b/openpi-assets/o"
CHUNK = 1024 * 1024
LOGGER = logging.getLogger(__name__)


def checksum(path):
    digest = google_crc32c.Checksum()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode("ascii")


def relative_path(item):
    name = item["name"]
    if not name.startswith(PREFIX):
        raise ValueError("Unexpected checkpoint prefix.")
    relative = PurePosixPath(name[len(PREFIX):])
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe checkpoint object path.")
    if not item.get("crc32c") or not str(item["generation"]).isdigit():
        raise ValueError("Object checksum or generation is missing.")
    return Path(*relative.parts)


def valid(path, item):
    return (path.is_file() and path.stat().st_size == int(item["size"])
            and checksum(path) == item["crc32c"])


def get_manifest(session):
    params = {"prefix": PREFIX, "maxResults": 1000,
              "fields": "nextPageToken,items(name,size,crc32c,generation)"}
    objects = []
    while True:
        response = session.get(API, params=params, timeout=(15, 30))
        response.raise_for_status()
        page = response.json()
        objects.extend(item for item in page.get("items", []) if not item["name"].endswith("/"))
        if not page.get("nextPageToken"):
            break
        params["pageToken"] = page["nextPageToken"]
    if not objects:
        raise ValueError("The official checkpoint listing is empty.")
    paths = [relative_path(item) for item in objects]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate checkpoint objects.")
    return objects


def fetch_tail(session, item, stage):
    expected = int(item["size"])
    for attempt in range(6):
        offset = stage.stat().st_size if stage.exists() else 0
        if offset == expected:
            return
        if offset > expected:
            raise ValueError("The repair file exceeds the official object size.")
        headers = {"Range": f"bytes={offset}-{expected - 1}", "Accept-Encoding": "identity"}
        url = API + "/" + quote(item["name"], safe="")
        try:
            with session.get(url, params={"alt": "media", "generation": item["generation"]},
                             headers=headers, stream=True, timeout=(15, 30)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    wanted = f"bytes {offset}-{expected - 1}/{expected}"
                    if response.headers.get("Content-Range") != wanted:
                        raise ValueError("The server returned an unexpected byte range.")
                elif response.status_code != 200 or offset:
                    raise ValueError("The server did not honor the resume request.")
                if int(response.headers.get("Content-Length", -1)) != expected - offset:
                    raise ValueError("The response length does not match the official object.")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("Unexpected content encoding prevents byte verification.")
                last_report = time.monotonic()
                with stage.open("ab") as stream:
                    for block in response.iter_content(CHUNK):
                        if not block:
                            continue
                        if offset + len(block) > expected:
                            raise ValueError("The response exceeds the official object size.")
                        stream.write(block)
                        offset += len(block)
                        if time.monotonic() - last_report >= 10:
                            LOGGER.info("Transfer %s: %.1f / %.1f MiB", item["name"],
                                        offset / CHUNK, expected / CHUNK)
                            last_report = time.monotonic()
                if offset != expected:
                    raise requests.ConnectionError("The response ended before all bytes arrived.")
                return
        except requests.RequestException as error:
            if attempt == 5:
                raise
            LOGGER.warning("Transfer interrupted; resuming saved bytes: %s", error)
            time.sleep(2)


def repair_one(session, item, root, backup_root):
    relative = relative_path(item)
    destination = root / relative
    stage = destination.with_name(destination.name + ".repair")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if valid(destination, item):
        return
    if not stage.exists() and destination.is_file() and destination.stat().st_size < int(item["size"]):
        shutil.copyfile(destination, stage)
    for fresh_attempt in range(2):
        fetch_tail(session, item, stage)
        if valid(stage, item):
            break
        if fresh_attempt:
            raise ValueError(f"CRC32C mismatch after a fresh transfer: {relative}")
        LOGGER.warning("Saved prefix failed CRC32C; retrying this object from byte zero: %s", relative)
        with stage.open("wb"):
            pass
    backup = backup_root / relative
    if destination.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists():
            raise FileExistsError(f"Refusing to replace an existing backup: {backup}")
        destination.replace(backup)
    try:
        stage.replace(destination)
    except BaseException:
        if backup.exists() and not destination.exists():
            backup.replace(destination)
        raise
    LOGGER.info("Verified and installed %s", relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair", action="store_true", help="Repair only failed official objects.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cache = Path(os.environ["OPENPI_DATA_HOME"]).resolve()
    results = Path(os.environ["PI_WORK"]).resolve() / "results"
    root = cache / BUCKET / "checkpoints/pi05_libero"
    if root.is_symlink() or root.resolve() != root:
        raise ValueError("The checkpoint must not redirect outside its cache path.")
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root.with_suffix(".lock")), timeout=1), requests.Session() as session:
        objects = get_manifest(session)
        failures = []
        for item in objects:
            path = root / relative_path(item)
            if not valid(path, item):
                failures.append(item)
                LOGGER.warning("Invalid object: %s, local=%s, expected=%s", item["name"],
                               path.stat().st_size if path.is_file() else "missing", item["size"])
        LOGGER.info("Official objects: %d; failed validation: %d", len(objects), len(failures))
        if failures and not args.repair:
            raise SystemExit("Checkpoint verification failed; use --repair to repair failed files.")
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_root = results / ("checkpoint_incomplete_" + stamp)

        def worker(item):
            with requests.Session() as worker_session:
                repair_one(worker_session, item, root, backup_root)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            # Retrieve every result so failed transfers cannot be reported as complete.
            for result in pool.map(worker, failures):
                pass
        if not all(valid(root / relative_path(item), item) for item in objects):
            raise SystemExit("Final checkpoint integrity verification failed.")
        results.mkdir(parents=True, exist_ok=True)
        report = {"bucket": BUCKET, "prefix": PREFIX, "verified_at": stamp,
                  "objects": objects, "repaired_files": len(failures), "backup": str(backup_root)}
        (results / "checkpoint-integrity.json").write_text(json.dumps(report, indent=2) + "\n")
        LOGGER.info("COMPLETE: all %d official objects passed size and CRC32C verification.", len(objects))


if __name__ == "__main__":
    main()
