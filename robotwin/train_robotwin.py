"""Train the paired small RoboTwin action, teacher, and position controls."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.training import optimizer

from model_runtime import Samples, load_model, merge, tree_digest


def make_projector(seed):
    keys = jax.random.split(jax.random.key(seed + 1), 2)
    return {"in_weight": jax.random.normal(keys[0], (2048, 512)) / np.sqrt(2048),
            "in_bias": jnp.zeros(512), "out_weight": jax.random.normal(keys[1], (512, 2048)) / np.sqrt(512),
            "out_bias": jnp.zeros(2048)}


def objective(graph, frozen, params, rng, observation, actions, teacher, mask, aligned):
    model = merge(graph, frozen, params["adapters"])
    if not aligned:
        return jnp.mean(model.compute_loss(rng, observation, actions, train=False)), jnp.float32(0)
    action_loss, visual = model.compute_loss(rng, observation, actions, train=False, return_visual=True)
    visual = visual.reshape(1, 3, 256, 2048).astype(jnp.float32)
    head = params["projector"]
    hidden = jax.nn.gelu(visual @ head["in_weight"] + head["in_bias"])
    projected = hidden @ head["out_weight"] + head["out_bias"]
    target = teacher.astype(jnp.float32)
    cosine = jnp.sum(projected * target, axis=-1) / jnp.maximum(
        jnp.linalg.norm(projected, axis=-1) * jnp.linalg.norm(target, axis=-1), 1e-6)
    return jnp.mean(action_loss), jnp.sum((1 - cosine) * mask) / jnp.sum(mask)


def write_adapters(path, params, state):
    tensors = {"/".join(key): np.asarray(value) for key, value in params["adapters"].items()}
    tensors.update({f"projector/{key}": np.asarray(value) for key, value in params.get("projector", {}).items()})
    tensors.update({f"optimizer/{index}": np.asarray(value) for index, value in enumerate(jax.tree.leaves(state))})
    with path.with_suffix(".part").open("wb") as stream:
        np.savez(stream, **tensors)
    path.with_suffix(".part").replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-spec", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("B", "C", "D"), required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if jax.default_backend() != "gpu" or args.steps < 1:
        raise ValueError("GPU execution and at least one update are required")
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    spec = json.loads(args.model_spec.read_text())
    aligned = args.group != "B"
    cfg, graph, frozen, adapters = load_model(spec, capture=aligned, seed=args.seed)
    frozen_before = tree_digest(frozen)
    initial_digest = tree_digest(adapters)
    data = Samples(args.dataset, spec, cfg, position=args.group == "D")
    samples = data.manifest["samples"]["train"]
    order = np.random.default_rng(args.seed).permutation(len(samples))
    params = {"adapters": adapters}
    if aligned:
        params["projector"] = make_projector(args.seed)
    projector_digest = tree_digest({(key,): value for key, value in params.get("projector", {}).items()})
    tx = optimizer.AdamW().create(optax.linear_schedule(5e-5 / 20, 5e-5, 19))
    state = tx.init(params)
    mask = jnp.asarray(data.mask)

    @jax.jit
    def update(frozen, params, state, rng, observation, actions, teacher):
        def loss(candidate):
            action, alignment = objective(graph, frozen, candidate, rng, observation, actions, teacher, mask, aligned)
            return action + 0.1 * alignment, (action, alignment)
        (total, (action, alignment)), gradients = jax.value_and_grad(loss, has_aux=True)(params)
        updates, new_state = tx.update(gradients, state, params)
        return optax.apply_updates(params, updates), new_state, {
            "loss": total, "action_loss": action, "alignment_loss": alignment,
            "adapter_gradient": optax.global_norm(gradients["adapters"]),
            "adapter_update": optax.global_norm(updates["adapters"])}

    @jax.jit
    def alignment_gradient(frozen, params, rng, observation, actions, teacher):
        def loss(candidate):
            return objective(graph, frozen, candidate, rng, observation, actions, teacher, mask, True)[1]
        return optax.global_norm(jax.grad(loss)(params)["adapters"])

    @jax.jit
    def validate(frozen, adapters, rng, observation, actions):
        return jnp.mean(merge(graph, frozen, adapters).compute_loss(rng, observation, actions, train=False))

    sequence = []
    gradient = None
    with (args.output / "updates.jsonl").open("x") as logs:
        for step in range(args.steps):
            tic = time.perf_counter()
            sample = samples[order[step % len(order)]]
            observation, actions = data.batch(sample)
            teacher = data.teacher(sample) if aligned else None
            rng = jax.random.fold_in(jax.random.key(args.seed), step)
            params, state, metrics = update(frozen, params, state, rng, observation, actions, teacher)
            values = {key: float(value) for key, value in metrics.items()}
            if not all(np.isfinite(value) for value in values.values()) or values["adapter_update"] <= 0:
                raise ValueError("Invalid policy update")
            if step == 0 and aligned:
                gradient = float(alignment_gradient(frozen, params, rng, observation, actions, teacher))
                if not np.isfinite(gradient) or gradient <= 0:
                    raise ValueError("Teacher supervision did not reach student LoRA")
            record = {"step": step + 1, "task": sample["task"], "episode": sample["episode"],
                      "frame": sample["frame"], "seconds": time.perf_counter() - tic, **values}
            sequence.append({key: record[key] for key in ("task", "episode", "frame")})
            logs.write(json.dumps(record) + "\n")
            logs.flush()
            print(json.dumps(record), flush=True)
            if step == 0 or step + 1 == args.steps:
                write_adapters(args.output / f"adapters_{step + 1:04d}.npz", params, state)
    validation = []
    for index, sample in enumerate(data.manifest["samples"]["validation"]):
        observation, actions = data.batch(sample)
        validation.append(float(validate(frozen, params["adapters"], jax.random.fold_in(jax.random.key(2718), index),
                                         observation, actions)))
    if not np.isfinite(validation).all() or tree_digest(frozen) != frozen_before:
        raise ValueError("Validation loss is nonfinite or frozen parameters changed")
    report = {"passed": True, "group": args.group, "steps": args.steps, "seed": args.seed,
              "initial_adapter_sha256": initial_digest, "initial_projector_sha256": projector_digest,
              "frozen_sha256": frozen_before, "frozen_unchanged": True,
              "order_sha256": hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
              "sample_sequence_sha256": hashlib.sha256(json.dumps(sequence, sort_keys=True).encode()).hexdigest(),
              "alignment_student_gradient": gradient, "validation_action_loss": float(np.mean(validation)),
              "dataset_manifest_sha256": hashlib.sha256((args.dataset / "manifest.json").read_bytes()).hexdigest(),
              "seconds": time.perf_counter() - started}
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
