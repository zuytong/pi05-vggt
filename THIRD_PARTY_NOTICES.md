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
- Selected inspected VGGT source snapshots remain governed by the upstream [VGGT License](licenses/VGGT-LICENSE.txt), preserved from revision `a288dd0`. The Apache-2.0 license for project additions does not replace that license.

## Project additions

RoboTwin pilot utilities use [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f), its pinned [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab/tree/fa431ecd893ee706883e64fe5fe1464ec8cd928d) integration, and [cuRobo v0.7.8](https://github.com/NVlabs/curobo/tree/d64c4b005459db10c5dd867d8b30a87d5bda9bdb). The RoboTwin image codec is loaded from the upstream checkout. Demonstration contact sheets derive from the pinned official [RoboTwin2.0 dataset](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186); runtime screenshots use its simulation assets. Upstream source, model, and asset terms continue to apply. Full third-party checkouts, model weights, and demonstration archives are not redistributed here.

The pinned RoboTwin [MIT license](licenses/RoboTwin-LICENSE.txt) is preserved. OpenPI-derived audit snapshots retain the upstream Apache-2.0 terms. Simulation videos and extracted frames reference the original benchmark assets; source snapshots are retained for auditing the recorded implementation.

Copyright (c) 2026 zuytong. Project utilities, experiment reports, and analysis are distributed under Apache-2.0, subject to the upstream notices for derived material. Simulation videos record runs using LIBERO and RoboTwin assets.
