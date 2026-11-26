"""Check the actual HDF5-to-VGGT input path before caching teacher targets."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from PIL import Image
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    sys.path[:0] = [str(run / "tools"), "/data/pi_vggt_sf/sources/vggt"]
    from cache_teacher import prepare_images

    codec_path = Path("/data/pi_robotwin_vggt/sources/RoboTwin/data/decode_image_bit.py")
    specification = importlib.util.spec_from_file_location("verified_teacher_codec", codec_path)
    codec = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(codec)
    manifest = json.loads((run / "data/manifest.json").read_text())
    checked = []
    for task in ("stack_blocks_three", "blocks_ranking_size"):
        sample = next(row for row in manifest["samples"]["train"] if row["task"] == task)
        images = []
        with h5py.File(run / "data" / sample["path"]) as episode:
            for camera in manifest["camera_order"]:
                image = codec.decode_image_bit(episode[f"vision/{camera}/colors"][sample["frame"]])
                if image.shape != (240, 320, 3) or image.dtype != np.uint8:
                    raise ValueError("Unexpected decoded teacher image")
                exported = run / "data/samples" / Path(sample["teacher"]).with_suffix(".npz")
                if exported.exists():
                    with np.load(exported, allow_pickle=False) as arrays:
                        np.testing.assert_array_equal(image, arrays[camera])
                images.append(Image.fromarray(image))
        views, mask, padded = prepare_images(images)
        if tuple(views.shape) != (1, 3, 3, 518, 518) or int(mask.sum()) != 576 or not torch.isfinite(views).all():
            raise ValueError("Unexpected teacher inputs or valid-patch mask")
        checked.append({"task": task, "cameras": 3, "views_shape": list(views.shape), "valid_patches": int(mask.sum())})
        del views
    print(json.dumps({"passed": True, "h5py": h5py.__version__, "opencv": cv2.__version__,
                      "numpy": np.__version__, "torch": torch.__version__, "samples": checked}), flush=True)


if __name__ == "__main__":
    main()
