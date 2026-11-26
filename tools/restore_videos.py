"""Verify and restore simulation-video paths from the release bundle."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def destination(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name or relative.suffix != ".mp4":
        raise ValueError("Invalid video destination")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Video destination leaves the repository")
    return path


def restore(root, archive_path, verify_only=False):
    root = root.resolve()
    index = json.loads((root / "docs/video-index.json").read_text(encoding="utf-8"))
    with archive_path.open("rb") as stream:
        if digest(stream) != index["archive"]["sha256"]:
            raise ValueError("Video archive failed SHA256 verification")
    verified = set()
    restored = skipped = 0
    with zipfile.ZipFile(archive_path) as archive:
        embedded = json.loads(archive.read("video-index.json"))
        if embedded["files"] != index["files"]:
            raise ValueError("Video archive manifest differs from this checkout")
        for row in index["files"]:
            path = destination(root, row["path"])
            expected_member = f"videos/{row['sha256']}.mp4"
            if row["member"] != expected_member or archive.getinfo(expected_member).file_size != row["bytes"]:
                raise ValueError("Video member name or size differs")
            if expected_member not in verified:
                with archive.open(expected_member) as stream:
                    if digest(stream) != row["sha256"]:
                        raise ValueError("A bundled video failed SHA256 verification")
                verified.add(expected_member)
            if verify_only:
                continue
            if path.exists():
                with path.open("rb") as stream:
                    if digest(stream) != row["sha256"]:
                        raise ValueError("An existing video differs; preserve and inspect it before restoring")
                skipped += 1
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.resolve() != destination(root, row["path"]):
                raise ValueError("Video parent changed while preparing the destination")
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as stream:
                    temporary = Path(stream.name)
                    with archive.open(expected_member) as source:
                        shutil.copyfileobj(source, stream)
                if path.exists():
                    raise FileExistsError("A video appeared while restoring; inspect before retrying")
                temporary.rename(path)
                restored += 1
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
    return {"passed": True, "video_paths": len(index["files"]), "unique_contents_verified": len(verified),
            "restored": restored, "existing_verified": skipped, "verify_only": verify_only}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(restore(args.root, args.archive, args.verify_only)), flush=True)


if __name__ == "__main__":
    main()
