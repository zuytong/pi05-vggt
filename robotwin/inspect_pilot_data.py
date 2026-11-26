"""Read one demonstration per pilot task using bounded HTTP range requests."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath

import h5py
import numpy as np
from PIL import Image
from remotezip import RemoteZip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--robotwin", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("robotwin_image_codec", args.robotwin / "data/decode_image_bit.py")
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    sources = json.loads(args.sources.read_text())["huggingface"]
    reports = []
    for item in sources["files"]:
        if not item["path"].startswith("dataset/"):
            continue
        task = PurePosixPath(item["path"]).parts[1]
        target = args.root / task
        target.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{sources['repo_id']}/resolve/{sources['revision']}/{item['path']}"
        with RemoteZip(url, timeout=(15, 60)) as archive:
            entries = archive.infolist()
            demonstrations = sorted(x.filename for x in entries if x.filename.endswith((".hdf5", ".h5")))
            if len(demonstrations) != 50:
                raise ValueError(f"Expected 50 demonstrations for {task}")
            member = archive.getinfo(demonstrations[0])
            if member.file_size > 256 << 20:
                raise ValueError("Sample exceeded the extraction budget")
            payload = archive.read(member.filename)
            path = target / PurePosixPath(member.filename).name
            path.write_bytes(payload)
            report = {
                "task": task, "revision": sources["revision"], "archive": item,
                "archive_sha256_verified": False,
                "verification": "HTTPS pinned revision, ZIP member CRC, extracted file SHA256",
                "demonstrations": len(demonstrations),
                "archive_uncompressed_bytes": sum(x.file_size for x in entries),
                "members": [x.filename for x in entries],
                "sample_member": member.filename, "sample_bytes": len(payload),
                "sample_crc32": member.CRC, "sample_sha256": hashlib.sha256(payload).hexdigest(),
                "datasets": [], "decoded_frames": [],
            }
        with h5py.File(path) as episode:
            def visit(name, value):
                if isinstance(value, h5py.Dataset):
                    report["datasets"].append({"path": name, "shape": list(value.shape), "dtype": str(value.dtype)})
            episode.visititems(visit)
            cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
            rgb_paths = [f"vision/{camera}/colors" for camera in cameras]
            if any(name not in episode for name in rgb_paths):
                raise ValueError(f"Missing policy cameras: {rgb_paths}")
            report["policy_cameras"] = list(cameras)
            report["excluded_camera"] = "cam_third_view"
            lengths = {episode[name].shape[0] for name in rgb_paths}
            if len(lengths) != 1 or min(lengths) < 2:
                raise ValueError("Camera time dimensions do not match")
            count = lengths.pop()
            for frame in (0, count // 2, count - 1):
                images = []
                for name in rgb_paths:
                    image = codec.decode_image_bit(episode[name][frame])
                    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                        raise ValueError(f"Invalid decoded RGB image: {name}")
                    images.append(Image.fromarray(image))
                    report["decoded_frames"].append({"camera": name, "frame": frame, "shape": list(image.shape)})
                canvas = Image.new("RGB", (sum(x.width for x in images), max(x.height for x in images)))
                offset = 0
                for image in images:
                    canvas.paste(image, (offset, 0))
                    offset += image.width
                canvas.save(target / f"cameras_frame_{frame:04d}.png")
            for description in report["datasets"]:
                dataset = episode[description["path"]]
                if dataset.dtype.kind in "fiu" and dataset.size < 1_000_000:
                    values = dataset[...]
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite values: {description['path']}")
                    description.update(minimum=float(values.min()), maximum=float(values.max()))
            report["frames"] = count
            joints = ("left_arm_joint_states", "left_ee_joint_states",
                      "right_arm_joint_states", "right_ee_joint_states")
            for group in ("state", "action"):
                values = np.concatenate([episode[f"{group}/{name}"][...] for name in joints], axis=-1)
                if values.shape != (count, 14) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid bimanual joint vector: {group}")
                report[f"{group}_shape"] = list(values.shape)
            instruction = episode["instructions"][()]
            report["instructions"] = instruction.decode() if isinstance(instruction, bytes) else str(instruction)
            report["frequency"] = int(episode["additional_info/frequency"][()])
        (target / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        reports.append({key: value for key, value in report.items() if key != "members"})
        print(json.dumps({key: report[key] for key in (
            "task", "demonstrations", "frames", "frequency", "state_shape", "action_shape",
            "sample_bytes", "sample_sha256", "archive_uncompressed_bytes")}), flush=True)
    (args.root / "report.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
