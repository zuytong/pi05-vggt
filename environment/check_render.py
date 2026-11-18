"""Render a task with no model inference to isolate simulator setup failures."""

import os
from pathlib import Path

from PIL import Image
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(0)
environment = OffScreenRenderEnv(
    bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
    camera_heights=256,
    camera_widths=256,
)
try:
    environment.seed(7)
    environment.reset()
    observation = environment.set_init_state(suite.get_task_init_states(0)[0])
    for _ in range(10):
        observation, _, _, _ = environment.step([0.0] * 6 + [-1.0])
    frame = observation["agentview_image"][::-1, ::-1].copy()
    assert frame.shape == (256, 256, 3)
    output = Path(os.environ["PI_WORK"]) / "results/render_probe.png"
    Image.fromarray(frame).save(output)
    print("Task:", task.language)
    print("Rendered image:", output)
finally:
    environment.close()
