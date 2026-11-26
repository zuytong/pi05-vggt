"""Verify the pinned SAPIEN renderer without robot assets or policy weights."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shader", choices=("default", "rt"), default="default")
    parser.add_argument("--denoiser", choices=("oidn", "optix", "none"), default="oidn")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "display_present": bool(os.environ.get("DISPLAY"))}
    started = time.perf_counter()
    try:
        import numpy as np
        from PIL import Image
        import sapien.core as sapien

        if args.shader == "rt":
            sapien.render.set_camera_shader_dir("rt")
            sapien.render.set_ray_tracing_samples_per_pixel(32)
            sapien.render.set_ray_tracing_path_depth(8)
            sapien.render.set_ray_tracing_denoiser(args.denoiser)
        report["sapien_version"] = importlib.metadata.version("sapien")
        report["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        engine = sapien.Engine()
        renderer = sapien.SapienRenderer()
        engine.set_renderer(renderer)
        scene = engine.create_scene()
        scene.set_timestep(1 / 250)
        scene.add_ground(0)
        scene.set_ambient_light([0.5, 0.5, 0.5])
        scene.add_directional_light([0, 0.5, -1], [1, 1, 1])
        material = renderer.create_material()
        material.base_color = [0.9, 0.1, 0.1, 1]
        builder = scene.create_actor_builder()
        builder.add_box_collision(half_size=[0.1, 0.1, 0.1])
        builder.add_box_visual(half_size=[0.1, 0.1, 0.1], material=material)
        actor = builder.build_kinematic(name="probe_cube")
        actor.set_pose(sapien.Pose([0, 0, 0.1]))
        camera = scene.add_camera("probe", width=320, height=240, fovy=1.0, near=0.05, far=10)
        camera.set_pose(sapien.Pose([-0.8, 0, 0.5], [0.973249, 0, 0.229753, 0]))
        for _ in range(5):
            scene.step()
        scene.update_render()
        camera.take_picture()
        color = camera.get_picture("Color")[..., :3]
        if color.shape != (240, 320, 3) or not np.isfinite(color).all():
            raise ValueError("Invalid rendered RGB frame")
        rgb = np.uint8(np.clip(color, 0, 1) * 255)
        red_pixels = int(((rgb[..., 0] > 2 * rgb[..., 1].astype(float)) & (rgb[..., 0] > 80)).sum())
        if red_pixels < 100 or float(rgb.std()) < 5:
            raise ValueError("The expected red cube was not visible")
        Image.fromarray(rgb).save(args.output / "cube.png")
        report.update(passed=True, frame_shape=list(rgb.shape), red_pixels=red_pixels,
                      rgb_std=float(rgb.std()), shader=args.shader,
                      denoiser=args.denoiser if args.shader == "rt" else None)
    except Exception:
        report["error"] = traceback.format_exc()
    report["seconds"] = time.perf_counter() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
