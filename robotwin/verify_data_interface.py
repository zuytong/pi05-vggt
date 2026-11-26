"""Verify camera order and joint-delta round trips before normalization."""

import argparse
import json
from pathlib import Path

import numpy as np
from openpi import transforms
from openpi.policies.aloha_policy import AlohaInputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    mask = transforms.make_bool_mask(6, -1, 6, -1)
    maximum = 0.0
    samples = manifest["samples"]["train"] + manifest["samples"]["validation"]
    for sample in samples:
        with np.load(args.dataset / "samples" / Path(sample["teacher"]).with_suffix(".npz"), allow_pickle=False) as archive:
            cameras = {"cam_high": archive["cam_head"].transpose(2, 0, 1),
                       "cam_left_wrist": archive["cam_left_wrist"].transpose(2, 0, 1),
                       "cam_right_wrist": archive["cam_right_wrist"].transpose(2, 0, 1)}
            expected = archive["actions"].copy()
            data = AlohaInputs(adapt_to_pi=False)({"images": cameras, "state": archive["state"],
                                                  "actions": archive["actions"], "prompt": sample["prompt"]})
            for key, source in zip(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"), cameras.values(), strict=True):
                np.testing.assert_array_equal(data["image"][key], source.transpose(1, 2, 0))
                assert bool(data["image_mask"][key])
            delta = transforms.DeltaActions(mask)(data)
            np.testing.assert_array_equal(delta["actions"][:, [6, 13]], expected[:, [6, 13]])
            recovered = transforms.AbsoluteActions(mask)(delta)["actions"]
            np.testing.assert_allclose(recovered, expected, rtol=0, atol=1e-6)
            maximum = max(maximum, float(np.max(np.abs(recovered - expected))))
    report = {"passed": True, "samples": len(samples), "three_cameras_exact": True,
              "joint_delta_roundtrip_max_abs_difference": maximum, "grippers_remain_absolute": True,
              "scope": "raw adapter only; checkpoint normalization is verified separately"}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
