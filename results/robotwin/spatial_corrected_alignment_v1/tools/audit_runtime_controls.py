"""Check temporal labels, preprocessing, loss semantics and policy parameter flow."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np


REFERENCE = Path("/data/pi_robotwin_vggt/experiments/spatial_v1")
LOW = REFERENCE.parent / "spatial_low_alignment_v1"
JOINTS = ("left_arm_joint_states", "left_ee_joint_states", "right_arm_joint_states", "right_ee_joint_states")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(output, name, value):
    (output / name).write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(value), flush=True)


def raw(output):
    import h5py

    data = REFERENCE / "data"
    manifest = read(data / "manifest.json")
    sets = {part: {s["path"] for s in rows} for part, rows in manifest["samples"].items()}
    assert not (sets["train"] & sets["validation"]), "A trajectory crosses splits"
    expected_hashes = {x["path"]: x["sha256"] for x in read(data / "sample-export.json")["files"]}
    teacher_names = []
    tail_samples = 0
    for episode in manifest["episodes"]:
        assert digest(data / episode["path"]) == episode["sha256"], "A raw trajectory changed"
    for partition, rows in manifest["samples"].items():
        for sample in rows:
            filename = Path("samples") / Path(sample["teacher"]).with_suffix(".npz")
            assert digest(data / filename) == expected_hashes[str(filename)], "An exported sample changed"
            with h5py.File(data / sample["path"], "r") as episode, np.load(data / filename, allow_pickle=False) as exported:
                states = np.concatenate([episode[f"state/{k}"][...] for k in JOINTS], axis=-1)
                actions = np.concatenate([episode[f"action/{k}"][...] for k in JOINTS], axis=-1)
                frame = sample["frame"]
                assert len(states) == len(actions) and 0 <= frame < len(states)
                indices = np.minimum(np.arange(frame, frame + 50), len(actions) - 1)
                np.testing.assert_array_equal(exported["state"], states[frame].astype(np.float32))
                np.testing.assert_array_equal(exported["actions"], actions[indices].astype(np.float32))
                assert np.isfinite(exported["state"]).all() and np.isfinite(exported["actions"]).all()
                assert isinstance(sample["prompt"], str) and sample["prompt"].strip()
                tail_samples += int(frame + 50 > len(actions))
            teacher_names.append(sample["teacher"])
    assert len(teacher_names) == len(set(teacher_names)) == 240
    save(output, "raw-controls.json", {"passed": True, "episodes_hashed": len(manifest["episodes"]),
         "samples_hashed_and_temporal_targets_compared": len(teacher_names), "tail_padded_samples": tail_samples,
         "train_validation_trajectory_disjoint": True, "additional_action_shift": 0,
         "scope": "Export agrees with original action fields; simulator dynamics are not inferred from equality to the next state"})


def preprocessing(output):
    import jax
    from openpi import transforms
    from model_runtime import Samples, data_config, make_config, policy_for_model

    assert jax.default_backend() == "cpu"
    spec = read(REFERENCE / "inputs/model-spec.json")
    cfg = make_config(spec)
    config, stats = data_config(spec, cfg)
    norm_file = Path(spec["checkpoint"]) / "assets" / spec["asset_id"] / "norm_stats.json"
    assert digest(norm_file) == spec["normalization_sha256"]
    data = Samples(REFERENCE / "data", spec, cfg)
    inverse = transforms.compose([*config.model_transforms.outputs,
        transforms.Unnormalize(stats, use_quantiles=config.use_quantile_norm), *config.data_transforms.outputs])
    with mock.patch("openpi.policies.policy.nnx_utils.module_jit", return_value=None):
        policy = policy_for_model(spec, cfg, SimpleNamespace(sample_actions=lambda *a: None))
    maximum = 0.
    padded_maximum = 0.
    for sample in data.manifest["samples"]["train"] + data.manifest["samples"]["validation"]:
        raw = data.raw(sample)
        normalized = data.transform(jax.tree.map(lambda x: x.copy() if isinstance(x, np.ndarray) else x, raw))
        inference_raw = {k: v for k, v in raw.items() if k != "actions"}
        inference = policy._input_transform(inference_raw)
        for key in ("image", "image_mask", "state", "tokenized_prompt", "tokenized_prompt_mask"):
            a, b = jax.tree.leaves(normalized[key]), jax.tree.leaves(inference[key])
            assert len(a) == len(b)
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y)
        recovered = inverse({"state": normalized["state"], "actions": normalized["actions"]})["actions"]
        np.testing.assert_allclose(recovered, raw["actions"], atol=2e-5, rtol=0)
        maximum = max(maximum, float(np.abs(recovered - raw["actions"]).max()))
        padded_maximum = max(padded_maximum, float(np.abs(normalized["actions"][:, 14:]).max()))
    assert padded_maximum == 0
    save(output, "preprocessing-controls.json", {"passed": True, "samples_compared": 240,
         "training_serving_observation_transforms_exact": True, "action_roundtrip_max_abs": maximum,
         "padded_action_dimensions_max_abs": padded_maximum, "quantile_normalization": config.use_quantile_norm,
         "normalization_sha256": digest(norm_file), "grippers_remain_absolute": True})


def gpu(output, dataset, seed):
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx
    from diagnose_spatial_alignment import compare_gradients, restore
    from model_runtime import Samples, load_model, make_config, merge, tree_digest
    from train_robotwin import make_projector, objective, write_adapters
    from openpi.training import optimizer

    assert jax.default_backend() == "gpu"
    spec = read(REFERENCE / "inputs/model-spec.json")
    cfg, graph, frozen, initial = load_model(spec, capture=True, seed=seed)
    base_hash = tree_digest(frozen)
    old = read(LOW / f"seed{seed}/train-C/verification.json")
    assert base_hash == old["frozen_sha256"]
    assert tree_digest(initial) == old["initial_adapter_sha256"]
    projector = make_projector(seed)
    assert tree_digest({(k,): v for k, v in projector.items()}) == old["initial_projector_sha256"]
    plain_cfg = make_config(spec, lora=True, capture=False)
    plain_graph, _ = nnx.split(nnx.eval_shape(plain_cfg.model.create, jax.random.key(seed)))
    data = Samples(dataset, spec, cfg)
    order = np.random.default_rng(seed).permutation(200)
    assert hashlib.sha256(order.astype("<i8").tobytes()).hexdigest() == old["order_sha256"]
    mask = jnp.asarray(data.mask)

    @jax.jit
    def parts(frozen, adapters, projector, rng, obs, actions, teacher):
        return objective(graph, frozen, {"adapters": adapters, "projector": projector}, rng, obs, actions, teacher, mask, True)

    @jax.jit
    def loss_grad(frozen, adapters, projector, rng, obs, actions, teacher):
        def loss(a):
            return parts(frozen, a, projector, rng, obs, actions, teacher)[0]
        return jax.value_and_grad(loss)(adapters)

    @jax.jit
    def plain_loss_grad(frozen, adapters, rng, obs, actions):
        return jax.value_and_grad(lambda a: jnp.mean(merge(plain_graph, frozen, a).compute_loss(rng, obs, actions, train=False)))(adapters)

    @jax.jit
    def inspect(frozen, params, rng, obs, actions, teacher):
        action, visual = merge(graph, frozen, params["adapters"]).compute_loss(rng, obs, actions, train=False, return_visual=True)
        head = params["projector"]
        hidden = jax.nn.gelu(visual.astype(jnp.float32) @ head["in_weight"] + head["in_bias"])
        projected = (hidden @ head["out_weight"] + head["out_bias"]).reshape(1, 3, 256, 2048)
        return jnp.mean(action), visual, projected

    @jax.jit
    def align_grad(frozen, params, rng, obs, actions, teacher):
        return jax.value_and_grad(lambda p: objective(graph, frozen, p, rng, obs, actions, teacher, mask, True)[1])(params)

    @jax.jit
    def sampled(frozen, adapters, rng, obs):
        return merge(plain_graph, frozen, adapters).sample_actions(rng, obs)

    selected = []
    for task in ("stack_blocks_three", "blocks_ranking_size"):
        selected.append(next((i, s) for i, s in enumerate(data.manifest["samples"]["validation"]) if s["task"] == task))
    reports = []
    adapters, trained_projector = restore(LOW / f"seed{seed}/train-C/adapters_0500.npz", initial)
    for state, current, head in (("initial", initial, projector), ("old_C500", adapters, trained_projector)):
        for index, sample in selected:
            obs, actions = data.batch(sample)
            teacher = jnp.asarray(data.teacher(sample))
            rng = jax.random.fold_in(jax.random.key(2718), index)
            params = {"adapters": current, "projector": head}
            loss, visual, projected = inspect(frozen, params, rng, obs, actions, teacher)
            a, actual = parts(frozen, current, head, rng, obs, actions, teacher)
            p, target = np.asarray(projected), np.asarray(teacher).astype(np.float32)
            cos = np.sum(p * target, axis=-1) / np.maximum(np.linalg.norm(p, axis=-1) * np.linalg.norm(target, axis=-1), 1e-6)
            manual = float(((1 - cos) * np.asarray(mask)).sum() / np.asarray(mask).sum())
            np.testing.assert_allclose(float(actual), manual, rtol=2e-5, atol=2e-6)
            altered = np.asarray(teacher).copy()
            altered[np.broadcast_to(np.asarray(mask[..., None]) == 0, altered.shape)] = 1000.
            _, masked = parts(frozen, current, head, rng, obs, actions, jnp.asarray(altered))
            np.testing.assert_allclose(float(actual), float(masked), atol=2e-6, rtol=0)
            _, visual_changed, _ = inspect(frozen, params, jax.random.fold_in(rng, 99), obs, actions + .37, teacher)
            visual_difference = float(np.abs(np.asarray(visual) - np.asarray(visual_changed)).max())
            assert visual_difference <= 1e-5, "Visual features depend on target actions or flow noise"
            b_loss, b_grad = plain_loss_grad(frozen, current, rng, obs, actions)
            c_loss, c_grad = loss_grad(frozen, current, head, rng, obs, actions, teacher)
            metrics = {k: float(v) for k, v in compare_gradients(b_grad, c_grad).items()}
            assert abs(float(b_loss) - float(c_loss)) <= 1e-7
            assert metrics["gradient_relative_l2"] <= 1e-6
            _, gradients = align_grad(frozen, params, rng, obs, actions, teacher)
            norms = {k: float(optax.global_norm(v)) for k, v in gradients.items()}
            assert all(np.isfinite(v) and v > 0 for v in norms.values())
            assert np.linalg.norm(p, axis=-1).min() > 1e-6 and np.linalg.norm(target, axis=-1).min() > 1e-6
            row = {"state": state, "task": sample["task"], "manual_alignment_loss_abs_difference": abs(float(actual) - manual),
                   "masked_target_change_abs_difference": abs(float(actual) - float(masked)),
                   "visual_target_action_and_noise_change_max_abs": visual_difference,
                   "B_C0_action_loss_abs_difference": abs(float(b_loss) - float(c_loss)),
                   "gradient_equivalence": metrics, "auxiliary_gradient_norms": norms}
            reports.append(row)
            print(json.dumps(row), flush=True)
    tx = optimizer.AdamW().create(optax.linear_schedule(5e-5 / 20, 5e-5, 19))
    params = {"adapters": adapters, "projector": trained_projector}
    scratch = output / f"serialization-seed{seed}.npz"
    write_adapters(scratch, params, tx.init(params))
    restored, restored_head = restore(scratch, initial)
    assert tree_digest(restored) == tree_digest(adapters)
    assert tree_digest({(k,): v for k, v in restored_head.items()}) == tree_digest({(k,): v for k, v in trained_projector.items()})
    obs, _ = data.batch(selected[0][1])
    expected = np.asarray(sampled(frozen, adapters, jax.random.key(123), obs))
    actual = np.asarray(sampled(frozen, restored, jax.random.key(123), obs))
    np.testing.assert_array_equal(expected, actual)
    assert np.isfinite(actual).all() and actual.shape == (1, 50, 32)
    assert tree_digest(frozen) == base_hash
    save(output, f"gpu-controls-seed{seed}.json", {"passed": True, "seed": seed, "records": reports,
         "frozen_sha256": base_hash, "frozen_unchanged": True, "matched_initial_adapters_projector_and_order": True,
         "serialization_adapters_and_projector_exact": True, "serialization_sampled_actions_exact": True,
         "scratch_checkpoint": scratch.name, "scratch_checkpoint_sha256": digest(scratch),
         "training_updates": 0, "dataset": str(dataset)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("raw", "preprocessing", "gpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=REFERENCE / "data")
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.mode == "gpu":
        gpu(args.output, args.dataset, args.seed)
    else:
        {"raw": raw, "preprocessing": preprocessing}[args.mode](args.output)
    print(json.dumps({"mode": args.mode, "seconds": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()
