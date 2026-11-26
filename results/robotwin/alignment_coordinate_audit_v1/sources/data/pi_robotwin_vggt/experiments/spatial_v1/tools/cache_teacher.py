"""Cache the paired teacher targets for the frozen small RoboTwin data split."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

from probe_teacher import WEIGHT_SHA256, extract_target, prepare_images
from vggt.models.vggt import VGGT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--robotwin", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--position", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    manifest_path = args.dataset / "manifest.json"
    original_manifest = manifest_path.read_bytes()
    manifest = json.loads(original_manifest)
    output = args.dataset / "teacher"
    output.mkdir(exist_ok=True)
    specification = {"weight_sha256": WEIGHT_SHA256, "cameras": manifest["camera_order"],
                     "source_rgb_shape": [240, 320, 3], "square_padding_rgb": [0, 0, 0],
                     "teacher_resolution": 518, "target_grid": 16, "align_corners": True}
    specification_path = output / "specification.json"
    if specification_path.exists() and json.loads(specification_path.read_text()) != specification:
        raise ValueError("Existing teacher cache has different preprocessing")
    if not specification_path.exists() and list(output.glob("*.npy")):
        raise ValueError("Existing teacher tensors have no provenance record")
    specification_path.write_text(json.dumps(specification, indent=2) + "\n")
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHT_SHA256:
        raise ValueError("Frozen teacher weights failed SHA256 verification")
    model = VGGT(enable_camera=False, enable_point=False, enable_depth=False, enable_track=False)
    with safe_open(args.checkpoint, framework="pt", device="cpu") as archive:
        parameters = {key.removeprefix("aggregator."): archive.get_tensor(key)
                      for key in archive.keys() if key.startswith("aggregator.")}
    model.aggregator.load_state_dict(parameters, strict=True)
    del parameters
    model.eval().requires_grad_(False).cuda()
    torch.cuda.reset_peak_memory_stats()
    spec = importlib.util.spec_from_file_location("robotwin_image_codec", args.robotwin / "data/decode_image_bit.py")
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    samples = manifest["samples"]["train"] + manifest["samples"]["validation"]
    records = []
    mask = None
    for index, sample in enumerate(samples):
        target_path = output / sample["teacher"]
        with h5py.File(args.dataset / sample["path"]) as episode:
            images = [Image.fromarray(codec.decode_image_bit(episode[f"vision/{camera}/colors"][sample["frame"]]))
                      for camera in manifest["camera_order"]]
        views, candidate_mask, _ = prepare_images(images)
        if mask is not None:
            np.testing.assert_array_equal(mask, candidate_mask)
        mask = candidate_mask
        if target_path.exists():
            target = np.load(target_path, allow_pickle=False)
        else:
            target = extract_target(model, views)
            with target_path.with_suffix(".part").open("wb") as stream:
                np.save(stream, target, allow_pickle=False)
            target_path.with_suffix(".part").replace(target_path)
        if target.shape != (3, 256, 2048) or target.dtype != np.float16 or not np.isfinite(target).all():
            raise ValueError("Invalid cached teacher target")
        records.append({"file": sample["teacher"], "sha256": hashlib.sha256(target_path.read_bytes()).hexdigest()})
        if index % 10 == 0:
            print(json.dumps({"cached": index + 1, "total": len(samples)}), flush=True)
        del views
    np.save(args.dataset / "valid-patches.npy", mask, allow_pickle=False)
    position = np.load(args.position, allow_pickle=False)
    if position.shape != (1, 3, 256, 2048) or position.dtype != np.float32 or not np.isfinite(position).all():
        raise ValueError("Invalid three-view position target")
    np.save(args.dataset / "position.npy", position, allow_pickle=False)
    report = {"passed": True, "samples": len(samples), "specification": specification,
              "source_manifest_sha256": hashlib.sha256(original_manifest).hexdigest(),
              "valid_patches": int(mask.sum()), "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1 << 20),
              "seconds": time.perf_counter() - started, "files": records,
              "position_sha256": hashlib.sha256((args.dataset / "position.npy").read_bytes()).hexdigest()}
    (args.dataset / "teacher-verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in ("files", "specification")}), flush=True)


if __name__ == "__main__":
    main()
