"""Train paired LoRA controls against offline VGGT targets."""

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import time

from flax import nnx, traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi.models import model as model_api
from openpi.training import checkpoints, config, optimizer
from openpi import transforms
from prepare_data import HORIZON, VIEWS, decode_views, read_rows

BASE = Path("/data/pi_libero/models/openpi-assets/checkpoints/pi05_libero")
SEED = 42
WEIGHT = 0.1
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def is_adapter(path):
    return path[:2] == ("PaliGemma", "llm") and "lora" in path[-1]


def load_model(capture_visual, adapter_file=None):
    baseline = config.get_config("pi05_libero")
    model_config = dataclasses.replace(
        baseline.model, paligemma_variant="gemma_2b_lora", capture_visual=capture_visual
    )
    shape = nnx.eval_shape(model_config.create, jax.random.key(SEED))
    graph, state = nnx.split(shape)
    expected = traverse_util.flatten_dict(state.to_pure_dict())
    frozen = traverse_util.flatten_dict(model_api.restore_params(BASE / "params", dtype=jnp.bfloat16))
    adapter_shapes = {key: spec for key, spec in expected.items() if is_adapter(key)}
    if not adapter_shapes or set(frozen) != set(expected) - set(adapter_shapes):
        raise ValueError("Base checkpoint does not match experimental model")
    if any(value.shape != expected[key].shape for key, value in frozen.items()):
        raise ValueError("Unexpected base checkpoint parameter shape")
    rng = np.random.default_rng(SEED)
    adapters = {}
    for key, spec in sorted(adapter_shapes.items()):
        value = (rng.normal(0, 0.01, size=spec.shape).astype(np.float32)
                 if key[-1].endswith("_a") else np.zeros(spec.shape, dtype=np.float32))
        adapters[key] = jax.device_put(value)
    if adapter_file:
        with np.load(adapter_file, allow_pickle=False) as archive:
            restored = {key: archive["/".join(key)] for key in adapters}
        if any(x.shape != adapter_shapes[key].shape or not np.isfinite(x).all()
               for key, x in restored.items()):
            raise ValueError("Invalid adapter checkpoint")
        adapters = jax.device_put(restored)
    return dataclasses.replace(baseline, model=model_config), graph, frozen, adapters


def merge(graph, frozen, adapters):
    state = nnx.State(traverse_util.unflatten_dict({
        key: nnx.Param(value).to_state() for key, value in {**frozen, **adapters}.items()
    }))
    return nnx.merge(graph, state)


class Samples:
    def __init__(self, data, dataset, train_config):
        self.data = data
        self.dataset = dataset
        self.rows = {}
        self.manifest = json.loads((dataset / "manifest.json").read_text())
        data_config = train_config.data.create(BASE / "assets", train_config.model)
        stats = checkpoints.load_norm_stats(BASE / "assets", data_config.asset_id)
        self.transform = transforms.compose([
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            transforms.Normalize(stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ])

    def batch(self, sample):
        episode, frame = sample["episode"], sample["frame"]
        if episode not in self.rows:
            path = self.data / f"episode_{episode:06d}.parquet"
            self.rows[episode] = read_rows(path)
        rows = self.rows[episode]
        row = rows[frame]
        example = {
            **{key: np.asarray(image) for key, image in zip(VIEWS, decode_views(row), strict=True)},
            "state": np.asarray(row["state"], dtype=np.float32),
            "actions": np.asarray([r["actions"] for r in rows[frame:frame + HORIZON]], dtype=np.float32),
            "prompt": sample["prompt"],
        }
        batch = self.transform(example)
        observation = model_api.Observation.from_dict(jax.tree.map(lambda x: np.asarray(x)[None], batch))
        if tuple(observation.images) != IMAGE_KEYS or tuple(bool(observation.image_masks[k][0]) for k in IMAGE_KEYS) != (
            True, True, False
        ):
            raise ValueError("Unexpected image tokens or masks")
        return observation, batch["actions"][None]

    def teacher(self, sample):
        return np.load(self.dataset / "teacher" / sample["teacher"], allow_pickle=False)[None]


def make_projector():
    keys = jax.random.split(jax.random.key(SEED + 1), 2)
    return {
        "in_weight": jax.random.normal(keys[0], (2048, 512)) / np.sqrt(2048),
        "in_bias": jnp.zeros(512),
        "out_weight": jax.random.normal(keys[1], (512, 2048)) / np.sqrt(512),
        "out_bias": jnp.zeros(2048),
    }


def objective(graph, frozen, params, rng, observation, actions, teacher, aligned):
    model = merge(graph, frozen, params["adapters"])
    if not aligned:
        return jnp.mean(model.compute_loss(rng, observation, actions, train=False)), jnp.float32(0)
    action_loss, visual = model.compute_loss(rng, observation, actions, train=False, return_visual=True)
    visual = visual.reshape(actions.shape[0], 2, 256, 2048).astype(jnp.float32)
    head = params["projector"]
    hidden = jax.nn.gelu(visual @ head["in_weight"] + head["in_bias"])
    projected = hidden @ head["out_weight"] + head["out_bias"]
    teacher = teacher.astype(jnp.float32)
    numerator = jnp.sum(projected * teacher, axis=-1)
    denominator = jnp.linalg.norm(projected, axis=-1) * jnp.linalg.norm(teacher, axis=-1)
    align = jnp.mean(1.0 - numerator / jnp.maximum(denominator, 1e-6))
    return jnp.mean(action_loss), align


def write_adapters(path, params, optimizer_state):
    tensors = {"/".join(key): np.asarray(value) for key, value in params["adapters"].items()}
    tensors.update({f"projector/{key}": np.asarray(value) for key, value in params.get("projector", {}).items()})
    tensors.update({f"optimizer/{index}": np.asarray(value)
                    for index, value in enumerate(jax.tree.leaves(optimizer_state))})
    with path.with_suffix(".part").open("wb") as handle:
        np.savez(handle, **tensors)
    path.with_suffix(".part").replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--group", choices=("B", "C"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--check-alignment", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    assert jax.default_backend() == "gpu", jax.devices()
    aligned = args.group == "C"
    cfg, graph, frozen, adapters = load_model(aligned)
    print(f"Loaded checkpoint on {jax.devices()[0]} with {len(adapters)} LoRA tensors", flush=True)
    data = Samples(args.data, args.dataset, cfg)
    samples = data.manifest["samples"]["train"]
    order = np.random.default_rng(SEED).permutation(len(samples))
    params = {"adapters": adapters}
    if aligned:
        params["projector"] = make_projector()
    schedule = optax.linear_schedule(5e-5 / 20, 5e-5, 19)
    tx = optimizer.AdamW().create(schedule)
    state = tx.init(params)

    @jax.jit
    def train(frozen, params, state, rng, observation, actions, teacher):
        def loss_fn(candidate):
            action, align = objective(graph, frozen, candidate, rng, observation, actions, teacher, aligned)
            return action + WEIGHT * align, (action, align)

        (loss, (action, align)), gradients = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = tx.update(gradients, state, params)
        result = optax.apply_updates(params, updates)
        return result, state, {
            "loss": loss, "action": action, "alignment": align,
            "adapter_gradient": optax.global_norm(gradients["adapters"]),
            "adapter_update": optax.global_norm(updates["adapters"]),
        }

    @jax.jit
    def alignment_gradient(frozen, params, rng, observation, actions, teacher):
        def loss_fn(candidate):
            return objective(graph, frozen, candidate, rng, observation, actions, teacher, True)[1]

        gradients = jax.grad(loss_fn)(params)
        return optax.global_norm(gradients["adapters"])

    @jax.jit
    def validate(frozen, adapters, rng, observation, actions):
        return jnp.mean(merge(graph, frozen, adapters).compute_loss(rng, observation, actions, train=False))

    for step in range(args.steps):
        tic = time.perf_counter()
        sample = samples[order[step % len(order)]]
        observation, actions = data.batch(sample)
        key = jax.random.fold_in(jax.random.key(SEED), step)
        teacher = data.teacher(sample) if aligned else None
        params, state, stats = train(frozen, params, state, key, observation, actions, teacher)
        result = {name: float(value) for name, value in stats.items()}
        if not all(np.isfinite(value) for value in result.values()) or result["adapter_update"] <= 0:
            raise ValueError(f"Invalid training update: {result}")
        record = {"step": step + 1, "episode": sample["episode"], "frame": sample["frame"],
                  "seconds": time.perf_counter() - tic, **result}
        print(json.dumps(record), flush=True)
        if step == 0 and args.check_alignment and aligned:
            norm = float(alignment_gradient(frozen, params, key, observation, actions, teacher))
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("Alignment loss did not reach student LoRA")
            print(json.dumps({"alignment_only_adapter_gradient": norm}), flush=True)
        if step == 0 or step + 1 == args.steps:
            write_adapters(args.output / f"adapters_{step + 1:04d}.npz", params, state)
    validation = []
    for index, sample in enumerate(data.manifest["samples"]["val"]):
        observation, actions = data.batch(sample)
        key = jax.random.fold_in(jax.random.key(2718), index)
        validation.append(float(validate(frozen, params["adapters"], key, observation, actions)))
    if not np.isfinite(validation).all():
        raise ValueError("Invalid held-out action loss")
    report = {
        "group": args.group, "steps": args.steps, "seed": SEED, "batch_size": 1,
        "alignment_weight": WEIGHT if aligned else 0, "block": 14 if aligned else None,
        "manifest_sha256": hashlib.sha256((args.dataset / "manifest.json").read_bytes()).hexdigest(),
        "checkpoint": str(BASE), "val_samples": len(validation), "val_action_loss": float(np.mean(validation)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (args.output / "verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
