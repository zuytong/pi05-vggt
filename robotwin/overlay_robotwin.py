"""Build the three-camera experimental OpenPI source tree from the pinned checkout."""

import argparse
from pathlib import Path
import shutil
import subprocess

REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one match: {old}")
    return source.replace(old, new)


def change(path, edits):
    source = path.read_text()
    for old, new in edits:
        source = replace_once(source, old, new)
    path.write_text(source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    head = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise ValueError(f"Unexpected OpenPI revision {head}")
    destination = args.output / "openpi"
    shutil.copytree(args.repo / "src/openpi", destination, ignore=shutil.ignore_patterns("__pycache__"))
    models = destination / "models"
    change(models / "pi0_config.py", [
        ("    pi05: bool = False\n", "    pi05: bool = False\n    capture_visual: bool = False\n"),
    ])
    change(models / "gemma.py", [
        ("    dropout_bdims: tuple[int, ...] = ()\n\n    @nn.compact",
         "    dropout_bdims: tuple[int, ...] = ()\n    capture_visual: bool = False\n\n    @nn.compact"),
        ("        return xs, kv_cache\n\n\nKVCache",
         "        visual = xs[0][:, :768] if self.capture_visual and xs[0] is not None else None\n"
         "        return xs, (kv_cache, visual)\n\n\nKVCache"),
        ("    adarms: bool = False\n\n    def setup",
         "    adarms: bool = False\n    capture_visual: bool = False\n\n    def setup"),
        ("            dropout_bdims=self.dropout_bdims,\n",
         "            dropout_bdims=self.dropout_bdims,\n            capture_visual=self.capture_visual,\n"),
        ("        deterministic: bool = True,\n    ) -> tuple[Sequence[at.Float[at.Array, \"b _t _d\"] | None], KVCache]:",
         "        deterministic: bool = True,\n        return_visual: bool = False,\n    ):"),
        ("        embedded, kv_cache = self.layers(embedded, kv_cache, positions, mask, adarms_cond, deterministic)",
         "        embedded, (kv_cache, visual) = self.layers(embedded, kv_cache, positions, mask, adarms_cond, deterministic)"),
        ("        return [\n            f(e, a)[0]",
         "        outputs = [\n            f(e, a)[0]"),
        ("        ], kv_cache\n\n    def init",
         "        ]\n        if return_visual:\n            return outputs, kv_cache, visual[13]\n"
         "        return outputs, kv_cache\n\n    def init"),
    ])
    change(models / "pi0.py", [
        ("                adarms=config.pi05,\n", "                adarms=config.pi05,\n"
         "                capture_visual=config.capture_visual,\n"),
        ("        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False\n"
         "    ) -> at.Float[at.Array, \"*b ah\"]:",
         "        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *,\n"
         "        train: bool = False, return_visual: bool = False,\n    ):"),
        ("        (prefix_out, suffix_out), _ = self.PaliGemma.llm(\n"
         "            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]\n"
         "        )",
         "        result = self.PaliGemma.llm(\n"
         "            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond],\n"
         "            return_visual=return_visual,\n        )\n        _, suffix_out = result[0]"),
        ("        return jnp.mean(jnp.square(v_t - u_t), axis=-1)",
         "        action_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)\n"
         "        if return_visual:\n            return action_loss, result[2]\n        return action_loss"),
    ])


if __name__ == "__main__":
    main()
