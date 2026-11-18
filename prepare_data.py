"""Extract frozen VGGT targets for selected LIBERO demonstrations."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

VIEWS = ("image", "wrist_image")
HORIZON = 10
REVISION = "20f6ab3"
TASKS = ("put the wine bottle on the rack", "open the top drawer and put the bowl inside")


def read_rows(path):
    return pq.read_table(path, columns=[
        *VIEWS, "state", "actions", "episode_index", "frame_index", "task_index"
    ]).to_pylist()


def load_vggt(checkpoint):
    import torch
    from safetensors import safe_open
    from vggt.models.vggt import VGGT

    model = VGGT(enable_camera=False, enable_point=False, enable_depth=False, enable_track=False)
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        params = {key.removeprefix("aggregator."): weights.get_tensor(key)
                  for key in weights.keys() if key.startswith("aggregator.")}
        model.aggregator.load_state_dict(params, strict=True)
    return model.eval().requires_grad_(False).cuda()


def decode_views(row):
    images = []
    for key in VIEWS:
        with Image.open(io.BytesIO(row[key]["bytes"])) as image:
            image = image.convert("RGB")
            if image.width != image.height:
                raise ValueError("Expected square LIBERO images")
            images.append(image)
    return images


def extract(model, images):
    import torch
    import torch.nn.functional as functional
    from torchvision.transforms import functional as vision

    # Square RGB inputs follow the official VGGT 518px bicubic preprocessing.
    views = torch.stack([
        vision.to_tensor(image.resize((518, 518), Image.Resampling.BICUBIC)) for image in images
    ]).unsqueeze(0).cuda()
    layers, start = model.aggregator(views)
    spatial = layers[-1][0, :, start:].float().reshape(2, 37, 37, 2048).permute(0, 3, 1, 2)
    resized = functional.interpolate(spatial, size=(16, 16), mode="bilinear", align_corners=True)
    target = resized.permute(0, 2, 3, 1).reshape(2, 256, 2048).half().cpu().numpy()
    if not np.isfinite(target).all():
        raise ValueError("Invalid VGGT features")
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--pilot-tasks", nargs="+", type=int)
    args = parser.parse_args()
    if args.formal and args.pilot_tasks:
        parser.error("--formal and --pilot-tasks are mutually exclusive")
    config = json.loads((args.data / "split.json").read_text()) if args.formal else {
        TASKS[0]: {"train": [380], "val": [381]},
        TASKS[1]: {"train": [382], "val": [383]},
    }
    if args.pilot_tasks:
        full_split = list(json.loads((args.data / "split.json").read_text()).items())
        config = {task: {part: ids[:1] for part, ids in split.items()}
                  for task, split in (full_split[index] for index in args.pilot_tasks)}
    episodes = {row["episode_index"]: row for row in
                map(json.loads, (args.data / "episodes.jsonl").read_text().splitlines())}
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "teacher"
    cache.mkdir(exist_ok=True)
    files = {}
    samples = {"train": [], "val": []}
    model = None
    started = time.perf_counter()
    import torch

    for task, split in config.items():
        for partition, indices in split.items():
            total = 100 if args.formal and partition == "train" else 50 if partition == "train" else 8
            for position, episode in enumerate(indices):
                path = args.data / f"episode_{episode:06d}.parquet"
                metadata = episodes[episode]
                rows = read_rows(path)
                if metadata["tasks"] != [task] or metadata["length"] != len(rows):
                    raise ValueError(f"Unexpected metadata for episode {episode}")
                if any(row["episode_index"] != episode or row["frame_index"] != index
                       for index, row in enumerate(rows)):
                    raise ValueError(f"Unexpected frame sequence for episode {episode}")
                if len({row["task_index"] for row in rows}) != 1:
                    raise ValueError(f"Inconsistent task index in episode {episode}")
                files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                count = total // len(indices) + (position < total % len(indices))
                frames = np.linspace(0, len(rows) - HORIZON, count, dtype=int)
                if len(np.unique(frames)) != count:
                    raise ValueError(f"Too few full action chunks in episode {episode}")
                for frame in frames:
                    row = rows[frame]
                    action_chunk = np.asarray([r["actions"] for r in rows[frame:frame + HORIZON]])
                    if action_chunk.shape != (HORIZON, 7) or not np.isfinite(action_chunk).all():
                        raise ValueError(f"Invalid action chunk at {episode}:{frame}")
                    if len(row["state"]) != 8 or not np.isfinite(row["state"]).all():
                        raise ValueError(f"Invalid state at {episode}:{frame}")
                    filename = None
                    if partition == "train":
                        filename = f"{episode:06d}_{frame:05d}.npy"
                        target_path = cache / filename
                        if target_path.exists():
                            target = np.load(target_path, allow_pickle=False)
                            if target.shape != (2, 256, 2048) or target.dtype != np.float16 or not np.isfinite(target).all():
                                raise ValueError(f"Invalid cached file {target_path}")
                        else:
                            if model is None:
                                model = load_vggt(args.checkpoint)
                                torch.cuda.reset_peak_memory_stats()
                            images = decode_views(row)
                            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                                target = extract(model, images)
                            with target_path.with_suffix(".part").open("wb") as output:
                                np.save(output, target, allow_pickle=False)
                            target_path.with_suffix(".part").replace(target_path)
                        if len(samples["train"]) % 25 == 0:
                            for key, image in zip(VIEWS, decode_views(row), strict=True):
                                image.save(args.output / f"{episode:06d}_{frame:05d}_{key}.png")
                    samples[partition].append({
                        "episode": episode, "frame": int(frame), "prompt": task, "teacher": filename,
                    })
                print(f"{partition} episode={episode} rows={len(rows)} anchors={count}", flush=True)
    manifest = {
        "dataset": "physical-intelligence/libero", "revision": REVISION, "views": VIEWS,
        "metadata_sha256": hashlib.sha256((args.data / "episodes.jsonl").read_bytes()).hexdigest(),
        "episode_files": files, "teacher": {
            "checkpoint": args.checkpoint.name, "sha256": "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e",
            "source": "a288dd0", "layer": "last_aggregator_block", "extra_pe": False,
            "preprocess": "square_rgb_bicubic_518", "grid": "37_to_16_bilinear_align_corners",
            "shape": [2, 256, 2048], "dtype": "float16",
        },
        "samples": samples, "elapsed_seconds": time.perf_counter() - started,
        "teacher_peak_mib": torch.cuda.max_memory_allocated() / 2**20 if model is not None else None,
    }
    path = args.output / "manifest.json"
    path.with_suffix(".part").write_text(json.dumps(manifest, indent=2))
    path.with_suffix(".part").replace(path)
    print({partition: len(items) for partition, items in samples.items()}, flush=True)


if __name__ == "__main__":
    main()
