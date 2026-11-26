"""Verify checkpoint normalization and publish the experiment model contract."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from openpi import transforms

from model_runtime import Samples, data_config, make_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    extracted = json.loads((args.root / "results/extracted-checkpoint.json").read_text())
    base = Path(extracted["checkpoint"])
    if len(extracted["norm_stats_files"]) != 1:
        raise ValueError("Checkpoint normalization assets are ambiguous")
    path = base / extracted["norm_stats_files"][0]
    asset_id = str(path.parent.relative_to(base / "assets"))
    statistics = json.loads(path.read_text())["norm_stats"]
    for name in ("state", "actions"):
        for key in ("mean", "std", "q01", "q99"):
            values = np.asarray(statistics[name][key])
            if values.shape != (14,) or not np.isfinite(values).all():
                raise ValueError("Expected finite fourteen-dimensional normalization statistics")
        if np.any(np.asarray(statistics[name]["q99"]) <= np.asarray(statistics[name]["q01"])):
            raise ValueError("Degenerate normalization quantiles")
    # Positive arm joint quantiles match raw RoboTwin radians, without Pi sign conversion.
    if not all(statistics["state"]["q01"][index] > -0.01 and statistics["state"]["q99"][index] > 1
               for index in (1, 2, 8, 9)):
        raise ValueError("The checkpoint joint convention requires further investigation")
    spec = {"checkpoint": str(base), "step": extracted["step"], "asset_id": asset_id,
            "adapt_to_pi": False, "use_delta_joint_actions": True, "action_horizon": 50,
            "normalization_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "archive_sha256": extracted["archive_sha256"]}
    cfg = make_config(spec)
    data, stats = data_config(spec, cfg)
    inverse = transforms.compose([*data.model_transforms.outputs,
                                  transforms.Unnormalize(stats, use_quantiles=data.use_quantile_norm),
                                  *data.data_transforms.outputs])
    samples = Samples(args.root / "data/pilot", spec, cfg)
    maximum = 0.0
    count = 0
    for sample in samples.manifest["samples"]["train"] + samples.manifest["samples"]["validation"]:
        raw = samples.raw(sample)
        expected = raw["actions"].copy()
        normalized = samples.transform(raw)
        recovered = inverse({"state": normalized["state"], "actions": normalized["actions"]})["actions"]
        np.testing.assert_allclose(recovered, expected, rtol=0, atol=2e-5)
        observation, actions = samples.batch(sample)
        maximum = max(maximum, float(np.max(np.abs(recovered - expected))))
        if actions.shape != (1, 50, 32):
            raise ValueError("Unexpected model action shape")
        count += 1
    original = Path("/data/pi_libero/openpi/src/openpi")
    vendor = args.root / "sources/RoboTwin/XPolicyLab/policy/Pi_05/openpi/src/openpi"
    sources = {}
    for name in ("models/pi0.py", "models/gemma.py", "models/siglip.py", "models/tokenizer.py"):
        if (original / name).read_bytes() != (vendor / name).read_bytes():
            raise ValueError("The shared policy runtime differs from the official model implementation")
        sources[name] = hashlib.sha256((original / name).read_bytes()).hexdigest()
    report = {"passed": True, "samples_verified": count, "action_roundtrip_max_abs_difference": maximum,
              "quantile_normalization": data.use_quantile_norm, "core_model_files_identical": sources,
              "model_spec": spec}
    (args.root / "results/model-config-verification.json").write_text(json.dumps(report, indent=2) + "\n")
    path = args.root / "results/model-spec.json"
    path.with_suffix(".part").write_text(json.dumps(spec, indent=2) + "\n")
    path.with_suffix(".part").replace(path)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
