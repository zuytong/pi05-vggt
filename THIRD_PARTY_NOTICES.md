# Third-party sources and attribution

This project evaluates LoRA adaptation of the released OpenPI π0.5 model with auxiliary feature supervision from frozen VGGT. The original models, benchmark, and alignment method belong to their respective authors.

## OpenPI

- Source and revision are [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479).
- OpenPI is distributed under Apache-2.0. Its license is preserved in [licenses/OpenPI-Apache-2.0.txt](licenses/OpenPI-Apache-2.0.txt).
- `overlay.py` derives an experimental source tree from that pinned checkout. The training and serving scripts use OpenPI's policy, transforms, model, and checkpoint interfaces. `evaluate_goal.py` imports the pinned evaluator's environment and quaternion utilities.

## LIBERO

- Source and revision are [Lifelong Robot Learning LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c).
- LIBERO is distributed under MIT. Its license is preserved in [licenses/LIBERO-MIT.txt](licenses/LIBERO-MIT.txt).
- Training demonstrations come from the [Physical Intelligence LeRobot conversion](https://huggingface.co/datasets/physical-intelligence/libero). Dataset metadata and episode hashes identify the selected demonstrations. The original dataset remains subject to its upstream terms.

## VGGT and Spatial Forcing

- VGGT source is obtained from [Meta's repository](https://github.com/facebookresearch/vggt) at revision `a288dd0`. The original [VGGT-1B weight distribution](https://huggingface.co/facebook/VGGT-1B) supplies the teacher checkpoint.
- Auxiliary intermediate feature supervision follows [Spatial Forcing](https://arxiv.org/abs/2510.12276). The JAX integration and controlled experiments in this repository adapt that approach to π0.5.
- Model weights and complete third-party checkouts are downloaded from upstream. Their use is governed by the applicable upstream licenses.

## Project additions

Copyright (c) 2026 zuytong. Project utilities, experiment reports, and analysis are distributed under Apache-2.0, subject to the upstream notices for derived material. Simulation videos record runs using LIBERO's assets.
