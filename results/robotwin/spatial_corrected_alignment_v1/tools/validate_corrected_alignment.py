"""Compare B and both C samplers through one common validation function."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diagnose_spatial_alignment import restore
from model_runtime import Samples, load_model, merge, tree_digest
from verify_corrected_alignment import LOW, REFERENCE, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads((args.run / "inputs/model-spec.json").read_text())
    cfg, graph, frozen, template = load_model(spec, capture=True)
    original = tree_digest(frozen)
    data = Samples(args.run / "data", spec, cfg)

    @jax.jit
    def loss(frozen, adapters, rng, observation, actions):
        return jnp.mean(merge(graph, frozen, adapters).compute_loss(rng, observation, actions, train=False))

    results = {}
    with (args.run / "validation-samples.jsonl").open("x") as stream:
        for seed in (42, 43):
            paths = {"B": REFERENCE / f"seed{seed}/train-B/adapters_0500.npz",
                     "old_C": LOW / f"seed{seed}/train-C/adapters_0500.npz",
                     "corrected_C": args.run / f"seed{seed}/train-C/adapters_0500.npz"}
            results[str(seed)] = {}
            for label, path in paths.items():
                adapters, _ = restore(path, template)
                values, tasks = [], {}
                for index, sample in enumerate(data.manifest["samples"]["validation"]):
                    observation, actions = data.batch(sample)
                    value = float(loss(frozen, adapters, jax.random.fold_in(jax.random.key(2718), index), observation, actions))
                    assert np.isfinite(value)
                    values.append(value)
                    tasks.setdefault(sample["task"], []).append(value)
                    stream.write(json.dumps({"seed": seed, "condition": label, "validation_index": index,
                                             "task": sample["task"], "action_loss": value}) + "\n")
                results[str(seed)][label] = {"action_loss": float(np.mean(values)), "samples": len(values),
                    "by_task": {k: float(np.mean(v)) for k, v in tasks.items()}, "checkpoint_sha256": digest(path)}
    assert tree_digest(frozen) == original
    result = {"passed": True, "conditions": results, "frozen_unchanged": True,
              "common_validation_rng": 2718, "scope": "Same compiled graph and forty validation anchors; not a rollout stopping rule"}
    (args.run / "validation-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
