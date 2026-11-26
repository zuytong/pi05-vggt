"""Shared three-camera policy configuration and paired LoRA model loading."""

import hashlib
import json
from pathlib import Path

from flax import nnx, traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from openpi import transforms
from openpi.models import model as model_api, pi0_config
from openpi.policies import policy as policy_api
from openpi.training import checkpoints, config


IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def make_config(spec, lora=False, capture=False):
    model = pi0_config.Pi0Config(pi05=True, action_horizon=50,
                               paligemma_variant="gemma_2b_lora" if lora else "gemma_2b",
                               capture_visual=capture)
    base = Path(spec["checkpoint"])
    factory = config.LeRobotAlohaDataConfig(
        repo_id=spec["asset_id"],
        assets=config.AssetsConfig(assets_dir=str(base / "assets"), asset_id=spec["asset_id"]),
        adapt_to_pi=spec["adapt_to_pi"], use_delta_joint_actions=spec["use_delta_joint_actions"],
        repack_transforms=transforms.Group(),
    )
    return config.TrainConfig(name="pi05_robotwin_pilot", model=model, data=factory)


def is_adapter(path):
    return path[:2] == ("PaliGemma", "llm") and "lora" in path[-1]


def load_model(spec, capture=False, adapter=None, seed=42, lora=True):
    cfg = make_config(spec, lora=lora, capture=capture)
    graph, state = nnx.split(nnx.eval_shape(cfg.model.create, jax.random.key(seed)))
    expected = traverse_util.flatten_dict(state.to_pure_dict())
    frozen = traverse_util.flatten_dict(model_api.restore_params(Path(spec["checkpoint"]) / "params", dtype=jnp.bfloat16))
    shapes = {key: value for key, value in expected.items() if is_adapter(key)}
    if set(frozen) != set(expected) - set(shapes):
        raise ValueError("The checkpoint parameter names do not match the policy")
    if any(value.shape != expected[key].shape for key, value in frozen.items()):
        raise ValueError("The checkpoint tensor shapes do not match the policy")
    if lora and not shapes:
        raise ValueError("No language transformer LoRA parameters were found")
    rng = np.random.default_rng(seed)
    adapters = {key: jax.device_put(rng.normal(0, 0.01, size=value.shape).astype(np.float32)
                                  if key[-1].endswith("_a") else np.zeros(value.shape, dtype=np.float32))
                for key, value in sorted(shapes.items())}
    if adapter is not None:
        with np.load(adapter, allow_pickle=False) as archive:
            restored = {key: archive["/".join(key)] for key in shapes}
        if any(value.shape != shapes[key].shape or not np.isfinite(value).all() for key, value in restored.items()):
            raise ValueError("Invalid LoRA checkpoint")
        adapters = jax.device_put(restored)
    return cfg, graph, frozen, adapters


def merge(graph, frozen, adapters):
    state = nnx.State(traverse_util.unflatten_dict({
        key: nnx.Param(value).to_state() for key, value in {**frozen, **adapters}.items()}))
    return nnx.merge(graph, state)


def tree_digest(parameters):
    digest = hashlib.sha256()
    for key, value in sorted(parameters.items()):
        digest.update("/".join(key).encode())
        digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def data_config(spec, cfg):
    base = Path(spec["checkpoint"])
    data = cfg.data.create(base / "assets", cfg.model)
    stats = checkpoints.load_norm_stats(base / "assets", data.asset_id)
    return data, stats


def policy_for_model(spec, cfg, model):
    data, stats = data_config(spec, cfg)
    return policy_api.Policy(
        model,
        transforms=[*data.data_transforms.inputs,
                    transforms.Normalize(stats, use_quantiles=data.use_quantile_norm),
                    *data.model_transforms.inputs],
        output_transforms=[*data.model_transforms.outputs,
                           transforms.Unnormalize(stats, use_quantiles=data.use_quantile_norm),
                           *data.data_transforms.outputs],
    )


class Samples:
    def __init__(self, dataset, spec, cfg, position=False):
        self.dataset = dataset
        self.manifest = json.loads((dataset / "manifest.json").read_text())
        self.position = np.load(dataset / "position.npy", allow_pickle=False) if position else None
        self.mask = np.load(dataset / "valid-patches.npy", allow_pickle=False).astype(np.float32)[None]
        if self.mask.shape != (1, 3, 256) or self.mask.sum() != 576:
            raise ValueError("Invalid content patch mask")
        if self.position is not None and self.position.shape != (1, 3, 256, 2048):
            raise ValueError("Invalid teacher position tensor")
        data, stats = data_config(spec, cfg)
        self.transform = transforms.compose([
            *data.data_transforms.inputs,
            transforms.Normalize(stats, use_quantiles=data.use_quantile_norm),
            *data.model_transforms.inputs,
        ])

    def raw(self, sample):
        filename = Path(sample["teacher"]).with_suffix(".npz")
        with np.load(self.dataset / "samples" / filename, allow_pickle=False) as archive:
            return {"images": {
                "cam_high": archive["cam_head"].transpose(2, 0, 1),
                "cam_left_wrist": archive["cam_left_wrist"].transpose(2, 0, 1),
                "cam_right_wrist": archive["cam_right_wrist"].transpose(2, 0, 1),
            }, "state": archive["state"], "actions": archive["actions"], "prompt": sample["prompt"]}

    def batch(self, sample):
        batch = self.transform(self.raw(sample))
        observation = model_api.Observation.from_dict(jax.tree.map(lambda value: np.asarray(value)[None], batch))
        if tuple(observation.images) != IMAGE_KEYS or not all(bool(observation.image_masks[key][0]) for key in IMAGE_KEYS):
            raise ValueError("All three policy cameras must be valid and ordered")
        if batch["actions"].shape != (50, 32) or not np.isfinite(batch["actions"]).all():
            raise ValueError("Invalid normalized action tensor")
        return observation, batch["actions"][None]

    def teacher(self, sample):
        target = np.load(self.dataset / "teacher" / sample["teacher"], allow_pickle=False)[None]
        if self.position is not None:
            target = target.astype(np.float32) + self.position
        return target
