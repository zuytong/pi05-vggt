"""Verify actual task observations and one joint action without policy weights."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("pick_dual_bottles", "stack_bowls_two"), required=True)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--expert", action="store_true")
    args = parser.parse_args()
    args.robotwin = args.robotwin.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.robotwin)
    sys.path[:0] = [str(args.robotwin), str(args.robotwin / "scripts"), str(args.robotwin / "XPolicyLab")]
    report = {"passed": False, "task": args.task, "environment_seed": args.seed, "expert_requested": args.expert}
    started = time.perf_counter()
    environment = None
    try:
        from eval_policy_xpolicylab import load_task_args, robotwin_obs_to_xpolicylab

        configuration, embodiment = load_task_args({"task_name": args.task, "policy_name": "Pi_05",
                                                   "task_config": "demo_clean"})
        configuration.update(eval_mode=True, render_freq=0, eval_video_log=False, collect_data=False)
        module = importlib.import_module(f"envs.{args.task}")
        environment = getattr(module, args.task)()
        environment.setup_demo(now_ep_num=0, seed=args.seed, is_test=True, **configuration)
        observation = environment.get_obs()
        converted = robotwin_obs_to_xpolicylab(observation, instruction=args.task, task_env=environment)
        images = []
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            image = np.asarray(converted["vision"][name]["color"])
            if image.shape != (240, 320, 3) or image.dtype != np.uint8:
                raise ValueError(f"Unexpected runtime camera: {name} {image.shape} {image.dtype}")
            images.append(Image.fromarray(image))
        canvas = Image.new("RGB", (960, 240))
        for index, image in enumerate(images):
            canvas.paste(image, (index * 320, 0))
        canvas.save(args.output / "runtime-cameras.png")
        names = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")
        state = np.concatenate([np.asarray(converted["state"][name]).reshape(-1) for name in names])
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Invalid runtime joint state")
        if args.expert:
            environment.play_once()
            report["expert_success"] = bool(environment.plan_success and environment.check_success())
        else:
            environment.take_action(state, action_type="qpos")
            if environment.take_action_cnt != 1:
                raise ValueError("A joint hold action did not advance the action counter")
        report.update(passed=True, embodiment=embodiment, state_shape=list(state.shape),
                      camera_shapes=[list(np.asarray(image).shape) for image in images],
                      step_limit=int(environment.step_lim), denoiser="optix")
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        if environment is not None:
            try:
                environment.close_env()
            except Exception:
                report["cleanup_error"] = traceback.format_exc()
    report["seconds"] = time.perf_counter() - started
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
