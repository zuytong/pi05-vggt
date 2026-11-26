"""Serve a pinned RoboTwin policy and reset its sampling seed per episode."""

import argparse
import json
import logging
from pathlib import Path

from flax import traverse_util
import jax
import numpy as np
from openpi.models.model import Observation
from openpi.serving import websocket_policy_server
from openpi.shared.nnx_utils import module_jit

from model_runtime import Samples, load_model, make_config, merge, policy_for_model


def make_policy(spec, adapter=None):
    cfg, graph, frozen, adapters = load_model(spec, adapter=adapter, lora=adapter is not None)
    return policy_for_model(spec, cfg, merge(graph, frozen, adapters))


class EpisodePolicy:
    def __init__(self, policy):
        self.policy = policy

    def infer(self, observation):
        seed = observation.pop("episode_seed", None)
        if seed is not None:
            self.policy._rng = jax.random.key(int(seed))
        return self.policy.infer(observation)


def verify_initial(spec, dataset, output):
    cfg, graph, frozen, adapters = load_model(spec, lora=True)
    experimental = merge(graph, frozen, adapters)
    baseline_cfg = make_config(spec, lora=False)
    baseline = baseline_cfg.model.load(traverse_util.unflatten_dict(frozen))
    policy = policy_for_model(spec, baseline_cfg, baseline)
    samples = Samples(dataset, spec, cfg)
    raw = samples.raw(samples.manifest["samples"]["train"][0])
    raw.pop("actions")
    inputs = policy._input_transform(jax.tree.map(lambda value: value, raw))
    observation = Observation.from_dict(jax.tree.map(lambda value: value[None], inputs))
    seed = jax.random.key(0)
    expected = np.asarray(module_jit(baseline.sample_actions)(seed, observation))
    actual = np.asarray(module_jit(experimental.sample_actions)(seed, observation))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    wrapped = EpisodePolicy(policy)
    first = np.asarray(wrapped.infer({**raw, "episode_seed": 123})["actions"])
    second = np.asarray(wrapped.infer({**raw, "episode_seed": 123})["actions"])
    if first.shape != (50, 14) or not np.isfinite(first).all():
        raise ValueError("Unexpected unnormalized policy action chunk")
    np.testing.assert_array_equal(first, second)
    report = {"passed": True, "zero_lora_max_abs_difference": float(np.max(np.abs(actual - expected))),
              "action_shape": list(first.shape), "seed_reset_repeatable": True,
              "image_masks": [bool(inputs["image_mask"][key]) for key in inputs["image_mask"]]}
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-spec", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--check-initial-equivalence", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    spec = json.loads(args.model_spec.read_text())
    if args.check_initial_equivalence:
        if args.dataset is None or args.adapter is not None:
            raise ValueError("Initial equivalence requires the dataset and no trained adapter")
        verify_initial(spec, args.dataset, args.check_initial_equivalence)
        return
    policy = make_policy(spec, args.adapter)
    websocket_policy_server.WebsocketPolicyServer(EpisodePolicy(policy), host="127.0.0.1", port=args.port).serve_forever()


if __name__ == "__main__":
    main()
