"""Use the official task setup and conversion functions for paired episodes."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch


TASKS = ("stack_blocks_three", "blocks_ranking_size")

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
JOINT_KEYS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")


def configure(root):
    root = root.resolve()
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "scripts"), str(root / "XPolicyLab")]


def create_task(name):
    from eval_policy_xpolicylab import load_task_args

    configuration, _ = load_task_args({"task_name": name, "task_config": "demo_clean", "policy_name": "Pi_05"})
    configuration.update(eval_mode=True, render_freq=0, eval_video_log=False, collect_data=False)
    module = importlib.import_module(f"envs.{name}")
    return getattr(module, name)(), configuration


def reset_task(environment, configuration, seed, episode):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    environment.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **configuration)


def encode_observation(observation, environment, instruction):
    from eval_policy_xpolicylab import robotwin_obs_to_xpolicylab

    converted = robotwin_obs_to_xpolicylab(observation, instruction=instruction, task_env=environment)
    images = {name: np.asarray(converted["vision"][name]["color"]) for name in CAMERAS}
    if any(image.shape != (240, 320, 3) or image.dtype != np.uint8 for image in images.values()):
        raise ValueError("Invalid runtime camera images")
    state = np.concatenate([np.asarray(converted["state"][key]).reshape(-1) for key in JOINT_KEYS]).astype(np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Invalid runtime robot state")
    return {"images": {"cam_high": images["cam_head"].transpose(2, 0, 1),
                       "cam_left_wrist": images["cam_left_wrist"].transpose(2, 0, 1),
                       "cam_right_wrist": images["cam_right_wrist"].transpose(2, 0, 1)},
            "state": state, "prompt": instruction}, images


def geometry(environment, task, observation):
    raw, images = encode_observation(observation, environment, task)
    if task not in TASKS:
        raise ValueError("Unknown spatial task")
    names = ("block1", "block2", "block3")
    values = list(raw["state"].astype(float))
    for name in names:
        pose = getattr(environment, name).get_pose()
        values.extend(np.asarray(pose.p, dtype=float))
        values.extend(np.asarray(pose.q, dtype=float))
    return np.asarray(values, dtype=np.float64), hashlib.sha256(
        b"".join(images[camera].tobytes() for camera in CAMERAS)).hexdigest()


def catalog_digest(catalog):
    return hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()
