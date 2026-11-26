"""Create an isolated, provenance-checked teacher cache with patch-center sampling."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


REFERENCE = Path("/data/pi_robotwin_vggt/experiments/spatial_v1/data")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for value in iter(lambda: stream.read(8 << 20), b""):
            h.update(value)
    return h.hexdigest()


def verify(dataset):
    report = json.loads((dataset / "teacher-verification.json").read_text())
    spec = json.loads((dataset / "teacher/specification.json").read_text())
    assert report["passed"] and spec["align_corners"] is False
    assert spec == report["specification"]
    assert digest(dataset / "manifest.json") == report["source_manifest_sha256"]
    assert digest(dataset / "valid-patches.npy") == report["mask_sha256"]
    manifest = json.loads((dataset / "manifest.json").read_text())
    names = {s["teacher"] for p in ("train", "validation") for s in manifest["samples"][p]}
    assert names == {x["file"] for x in report["files"]} and len(names) == 240
    for entry in report["files"]:
        path = dataset / "teacher" / entry["file"]
        assert path.is_file() and digest(path) == entry["sha256"]
        value = np.load(path, allow_pickle=False, mmap_mode="r")
        assert value.shape == (3, 256, 2048) and value.dtype == np.float16 and np.isfinite(value).all()
    assert not (dataset / "position.npy").exists(), "This cache is approved for C only"
    return {"passed": True, "targets": len(names), "align_corners": False,
            "cache_report_sha256": digest(dataset / "teacher-verification.json"), "C_only": True}


def build(dataset, checkpoint):
    import torch
    import torch.nn.functional as functional
    from PIL import Image
    from safetensors import safe_open
    from probe_teacher import WEIGHT_SHA256, prepare_images
    from vggt.models.vggt import VGGT

    started = time.monotonic()
    assert digest(checkpoint) == WEIGHT_SHA256
    dataset.mkdir()
    for name in ("manifest.json", "samples", "raw", "valid-patches.npy"):
        (dataset / name).symlink_to(REFERENCE / name, target_is_directory=(REFERENCE / name).is_dir())
    teacher = dataset / "teacher"
    teacher.mkdir()
    specification = json.loads((REFERENCE / "teacher/specification.json").read_text())
    specification["align_corners"] = False
    (teacher / "specification.json").write_text(json.dumps(specification, indent=2) + "\n")
    model = VGGT(enable_camera=False, enable_point=False, enable_depth=False, enable_track=False)
    with safe_open(checkpoint, framework="pt", device="cpu") as archive:
        parameters = {k.removeprefix("aggregator."): archive.get_tensor(k)
                      for k in archive.keys() if k.startswith("aggregator.")}
    model.aggregator.load_state_dict(parameters, strict=True)
    del parameters
    model.eval().requires_grad_(False).cuda()
    torch.cuda.reset_peak_memory_stats()
    manifest = json.loads((dataset / "manifest.json").read_text())
    mask = np.load(dataset / "valid-patches.npy", allow_pickle=False)
    records = []
    differences = []
    for index, sample in enumerate(manifest["samples"]["train"] + manifest["samples"]["validation"]):
        with np.load(dataset / "samples" / Path(sample["teacher"]).with_suffix(".npz"), allow_pickle=False) as raw:
            images = [Image.fromarray(raw[camera]) for camera in manifest["camera_order"]]
        views, current_mask, _ = prepare_images(images)
        np.testing.assert_array_equal(mask, current_mask)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            layers, start = model.aggregator(views)
        assert start == 5
        spatial = layers[-1][0, :, start:].float().reshape(3, 37, 37, 2048).permute(0, 3, 1, 2)
        target = functional.interpolate(spatial, size=(16, 16), mode="bilinear", align_corners=False)
        target = target.permute(0, 2, 3, 1).reshape(3, 256, 2048).half().cpu().numpy()
        assert target.shape == (3, 256, 2048) and np.isfinite(target).all()
        assert np.linalg.norm(target.astype(np.float32), axis=-1).min() > 1e-6
        path = teacher / sample["teacher"]
        with path.with_suffix(".part").open("xb") as stream:
            np.save(stream, target, allow_pickle=False)
        path.with_suffix(".part").replace(path)
        old = np.load(REFERENCE / "teacher" / sample["teacher"], allow_pickle=False).astype(np.float32)
        delta = float(np.linalg.norm((target.astype(np.float32) - old)[mask]) / np.linalg.norm(old[mask]))
        differences.append({"task": sample["task"], "teacher": sample["teacher"], "valid_relative_l2": delta})
        records.append({"file": sample["teacher"], "sha256": digest(path)})
        if index % 20 == 0 or index == 239:
            print(json.dumps({"generated": index + 1, "total": 240, "seconds": time.monotonic() - started}), flush=True)
        del views, layers, spatial
    report = {"passed": True, "samples": 240, "specification": specification,
              "source_manifest_sha256": digest(dataset / "manifest.json"),
              "mask_sha256": digest(dataset / "valid-patches.npy"), "valid_patches": int(mask.sum()),
              "builder_sha256": digest(Path(__file__)), "teacher_input_source_sha256": digest(Path(__file__).with_name("probe_teacher.py")),
              "files": records, "differences_from_old_cache": differences,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1 << 20),
              "seconds": time.monotonic() - started,
              "position": "Not provided; C only, D requires a separately corrected positional target"}
    (dataset / "teacher-verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return verify(dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.dataset) if args.verify_only else build(args.dataset, args.checkpoint)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
