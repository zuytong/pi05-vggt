"""Require a real GPU operation before starting a model service."""

import jax
import jax.numpy as jnp
import numpy as np

devices = jax.devices()
print("Devices:", devices)
assert any(device.platform == "gpu" for device in devices)
value = (jnp.ones((32, 32)) @ jnp.ones((32, 32))).block_until_ready()
assert all(device.platform == "gpu" for device in value.devices())
assert np.allclose(np.asarray(value), 32.0)
print("GPU computation passed.")
