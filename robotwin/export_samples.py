"""Export audited raw samples for the existing Python 3.11 policy environment."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np


JOINT_KEYS = ("left_arm_joint_states", "left_ee_joint_states", "right_arm_joint_states", "right_ee_joint_states")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--robotwin", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    spec = importlib.util.spec_from_file_location("robotwin_image_codec", args.robotwin / "data/decode_image_bit.py")
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    output = args.dataset / "samples"
    output.mkdir(exist_ok=True)
    records = []
    for sample in manifest["samples"]["train"] + manifest["samples"]["validation"]:
        with h5py.File(args.dataset / sample["path"]) as episode:
            frame = sample["frame"]
            states = np.concatenate([episode[f"state/{key}"][...] for key in JOINT_KEYS], axis=-1)
            actions = np.concatenate([episode[f"action/{key}"][...] for key in JOINT_KEYS], axis=-1)
            # HDF5 actions already target the next state; do not shift them again.
            indices = np.minimum(np.arange(frame, frame + 50), len(actions) - 1)
            arrays = {"state": states[frame].astype(np.float32), "actions": actions[indices].astype(np.float32)}
            for camera in manifest["camera_order"]:
                arrays[camera] = codec.decode_image_bit(episode[f"vision/{camera}/colors"][frame])
            if arrays["state"].shape != (14,) or arrays["actions"].shape != (50, 14):
                raise ValueError("Invalid raw policy sample dimensions")
            path = output / Path(sample["teacher"]).with_suffix(".npz")
            with path.with_suffix(".part").open("wb") as stream:
                np.savez(stream, **arrays)
            path.with_suffix(".part").replace(path)
            records.append({"path": str(path.relative_to(args.dataset)),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    report = {"passed": True, "count": len(records), "horizon": 50,
              "tail_padding": "repeat final absolute joint target", "additional_action_shift": 0,
              "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "files": records}
    (args.dataset / "sample-export.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "files"}))


if __name__ == "__main__":
    main()
