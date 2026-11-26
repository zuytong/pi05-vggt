"""Check three-view VGGT targets and padding masks on decoded RoboTwin RGB."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as functional
from safetensors import safe_open
from torchvision.transforms.functional import to_tensor

from vggt.heads.utils import create_uv_grid, position_grid_to_embed
from vggt.models.vggt import VGGT


WEIGHT_SHA256 = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"


def prepare_views(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if rgb.width != 960 or rgb.height != 240:
            raise ValueError("Expected the audited three-camera 320x240 contact sheet")
        images = [rgb.crop((index * 320, 0, (index + 1) * 320, 240)) for index in range(3)]
    return prepare_images(images)


def prepare_images(images):
    if len(images) != 3 or any(image.size != (320, 240) for image in images):
        raise ValueError("Expected three audited 320x240 RGB cameras")
    teacher = []
    padded = []
    for image in images:
        square = Image.new("RGB", (320, 320), (0, 0, 0))
        square.paste(image, (0, 40))
        padded.append(square)
        teacher.append(to_tensor(square.resize((518, 518), Image.Resampling.BICUBIC)))
    mask = np.zeros((3, 16, 16), dtype=bool)
    # Full student patches within rows [28,196) contain only the camera image.
    mask[:, 2:14, :] = True
    return torch.stack(teacher)[None].cuda(), mask.reshape(3, 256), padded


def extract_target(model, views):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        layers, start = model.aggregator(views)
        spatial = layers[-1][0, :, start:].float().reshape(3, 37, 37, 2048).permute(0, 3, 1, 2)
        resized = functional.interpolate(spatial, size=(16, 16), mode="bilinear", align_corners=True)
        return resized.permute(0, 2, 3, 1).reshape(3, 256, 2048).half().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHT_SHA256:
        raise ValueError("VGGT checkpoint does not match the existing verified teacher")
    model = VGGT(enable_camera=False, enable_point=False, enable_depth=False, enable_track=False)
    with safe_open(args.checkpoint, framework="pt", device="cpu") as weights:
        params = {key.removeprefix("aggregator."): weights.get_tensor(key)
                  for key in weights.keys() if key.startswith("aggregator.")}
    model.aggregator.load_state_dict(params, strict=True)
    del params
    model.eval().requires_grad_(False).cuda()
    torch.cuda.reset_peak_memory_stats()
    results = []
    for task in ("pick_dual_bottles", "stack_bowls_two"):
        path = args.samples / task / "cameras.png"
        views, mask, padded = prepare_views(path)
        target = extract_target(model, views)
        if target.shape != (3, 256, 2048) or not np.isfinite(target).all() or int(mask.sum()) != 576:
            raise ValueError("Invalid three-view teacher target")
        np.save(args.output / f"{task}_teacher.npy", target, allow_pickle=False)
        np.save(args.output / f"{task}_valid.npy", mask, allow_pickle=False)
        for index, image in enumerate(padded):
            image.save(args.output / f"{task}_view_{index}_padded.png")
        results.append({"task": task, "source_png_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "teacher_shape": list(target.shape), "teacher_dtype": str(target.dtype),
                        "valid_patches": int(mask.sum()), "student_visual_tokens": 768})
        print(json.dumps(results[-1]), flush=True)
        del views
    grid = create_uv_grid(37, 37, aspect_ratio=1.0, dtype=torch.float32, device="cpu")
    embedding = position_grid_to_embed(grid, 2048) * 0.1
    position = functional.interpolate(embedding.permute(2, 0, 1)[None], size=(16, 16),
                                     mode="bilinear", align_corners=True)
    position = position.permute(0, 2, 3, 1).reshape(1, 1, 256, 2048).expand(1, 3, -1, -1).numpy().copy()
    if not np.isfinite(position).all() or np.max(np.abs(position[:, :, 0] - position[:, :, -1])) <= 0.01:
        raise ValueError("Position target must depend on patch location")
    np.testing.assert_array_equal(position[:, 0], position[:, 1])
    np.testing.assert_array_equal(position[:, 1], position[:, 2])
    np.save(args.output / "position.npy", position, allow_pickle=False)
    report = {"passed": True, "scope": "teacher feature and position target extraction only",
              "checkpoint_sha256": digest.hexdigest(), "camera_order": ["head", "left_wrist", "right_wrist"],
              "geometry": "black square padding before 518px bicubic teacher resize",
              "student_geometry": "320x240 -> 224x168, black padding 28px above and below",
              "pooling": "37x37 to 16x16, bilinear, align_corners=True",
              "position_shape": list(position.shape), "samples": results,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1 << 20),
              "seconds": time.perf_counter() - started}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
