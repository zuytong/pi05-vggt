"""Evaluate old B/C and the lower-weight candidate through one shared loss path."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diagnose_spatial_alignment import restore
from model_runtime import Samples,load_model,merge,tree_digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    args = parser.parse_args()
    spec = json.loads((args.reference/"inputs/model-spec.json").read_text())
    cfg,graph,frozen,template = load_model(spec,capture=True,seed=42)
    original = tree_digest(frozen)
    data = Samples(args.reference/"data",spec,cfg)

    @jax.jit
    def loss(frozen,adapters,rng,observation,actions):
        return jnp.mean(merge(graph,frozen,adapters).compute_loss(rng,observation,actions,train=False))

    results = {}
    with (args.run/"validation-samples.jsonl").open("x") as stream:
        for seed in (42,43):
            paths = {"B":args.reference/f"seed{seed}/train-B/adapters_0500.npz",
                     "C_0_1":args.reference/f"seed{seed}/train-C/adapters_0500.npz",
                     "C_0_01":args.run/f"seed{seed}/train-C/adapters_0500.npz"}
            results[str(seed)] = {}
            for label,path in paths.items():
                adapters,projector = restore(path,template)
                values = []
                tasks = {}
                for index,sample in enumerate(data.manifest["samples"]["validation"]):
                    observation,actions = data.batch(sample)
                    value = float(loss(frozen,adapters,jax.random.fold_in(jax.random.key(2718),index),observation,actions))
                    if not np.isfinite(value):
                        raise ValueError("A validation action loss is nonfinite")
                    values.append(value)
                    tasks.setdefault(sample["task"],[]).append(value)
                    row = {"seed":seed,"condition":label,"validation_index":index,"task":sample["task"],
                           "episode":sample["episode"],"frame":sample["frame"],"action_loss":value}
                    stream.write(json.dumps(row)+"\n");stream.flush()
                results[str(seed)][label] = {"action_loss":float(np.mean(values)),"samples":len(values),
                    "by_task":{task:float(np.mean(items)) for task,items in tasks.items()},
                    "checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
                del adapters,projector
    if tree_digest(frozen) != original:
        raise ValueError("Validation modified a frozen tensor")
    lower_than_previous = all(results[str(seed)]["C_0_01"]["action_loss"] < results[str(seed)]["C_0_1"]["action_loss"] for seed in (42,43))
    near_both_baselines = all(results[str(seed)]["C_0_01"]["action_loss"] <= 1.1*results[str(seed)]["B"]["action_loss"] for seed in (42,43))
    output = {"passed":True,"conditions":results,"source":"One compiled captured-visual graph with the same validation RNG and inputs for all six checkpoints",
              "lower_weight_improves_both_C_references":lower_than_previous,
              "lower_weight_within_ten_percent_of_B_both_seeds":near_both_baselines,
              "candidate_for_fresh_case_rollout_review":lower_than_previous and near_both_baselines,
              "new_rollout_episodes":0,"frozen_sha256":original,"frozen_unchanged":True,
              "scope":"Offline validation does not establish closed-loop success gains"}
    (args.run/"comparison.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output),flush=True)


if __name__ == "__main__":
    main()
