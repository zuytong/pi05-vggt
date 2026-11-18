"""Serve a LIBERO policy reloaded from its base checkpoint and LoRA weights."""

import argparse
import logging
from pathlib import Path

import jax
import numpy as np

from openpi import transforms
from openpi.policies import policy as policy_api, policy_config
from openpi.serving import websocket_policy_server
from openpi.training import checkpoints, config
from train_goal import BASE, load_model, merge


def make_policy(adapter_path=None):
    if adapter_path is None:
        return policy_config.create_trained_policy(config.get_config("pi05_libero"), BASE)
    cfg, graph, frozen, adapters = load_model(False, adapter_path)
    model = merge(graph, frozen, adapters)
    data = cfg.data.create(BASE / "assets", cfg.model)
    stats = checkpoints.load_norm_stats(BASE / "assets", data.asset_id)
    return policy_api.Policy(
        model,
        transforms=[
            transforms.InjectDefaultPrompt(None),
            *data.data_transforms.inputs,
            transforms.Normalize(stats, use_quantiles=data.use_quantile_norm),
            *data.model_transforms.inputs,
        ],
        output_transforms=[
            *data.model_transforms.outputs,
            transforms.Unnormalize(stats, use_quantiles=data.use_quantile_norm),
            *data.data_transforms.outputs,
        ],
    )


class EpisodePolicy:
    def __init__(self, policy):
        self.policy = policy

    def infer(self, observation):
        seed = observation.pop("episode_seed", None)
        if seed is not None:
            self.policy._rng = jax.random.key(int(seed))
        return self.policy.infer(observation)


def check_initial_equivalence():
    baseline = make_policy()
    cfg, graph, frozen, adapters = load_model(False)
    del cfg
    original = baseline._model
    experimental = merge(graph, frozen, adapters)
    data = baseline._input_transform({
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "put the wine bottle on the rack",
    })
    from openpi.models.model import Observation
    from openpi.shared.nnx_utils import module_jit

    observation = Observation.from_dict(jax.tree.map(lambda x: x[None], data))
    seed = jax.random.key(0)
    expected = np.asarray(module_jit(original.sample_actions)(seed, observation))
    actual = np.asarray(module_jit(experimental.sample_actions)(seed, observation))
    np.testing.assert_allclose(expected, actual, rtol=1e-5, atol=1e-5)
    print(f"Zero-initialized LoRA matches base policy: max_abs_diff={np.max(np.abs(expected-actual))}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--check-initial-equivalence", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.check_initial_equivalence:
        check_initial_equivalence()
        return
    model = make_policy(args.adapter)
    websocket_policy_server.WebsocketPolicyServer(EpisodePolicy(model), host="127.0.0.1", port=args.port).serve_forever()


if __name__ == "__main__":
    main()
