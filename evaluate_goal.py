"""Evaluate paired policies on fixed LIBERO initial states."""

import argparse
from collections import deque
import json
from pathlib import Path
import runpy
import time

import imageio
import numpy as np
from openpi_client import image_tools, websocket_client_policy

OPENPI = Path("/data/pi_libero/openpi")
STEP_LIMITS = {"libero_goal": 300, "libero_10": 520}
ENV_SEED = 7


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--suite", choices=tuple(STEP_LIMITS), default="libero_goal")
    parser.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--videos", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    original = runpy.run_path(str(OPENPI / "examples/libero/main.py"))
    from libero.libero import benchmark

    np.random.seed(ENV_SEED)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=args.port)
    started = time.monotonic()
    with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as logs:
        for task_id in args.tasks:
            task = suite.get_task(task_id)
            initial_states = suite.get_task_init_states(task_id)
            if args.trials > len(initial_states):
                raise ValueError("Too many trials for the fixed state catalog")
            env, prompt = original["_get_libero_env"](task, original["LIBERO_ENV_RESOLUTION"], ENV_SEED)
            try:
                for index in range(args.trials):
                    seed = int(np.random.SeedSequence([args.seed, task_id, index]).generate_state(1)[0])
                    record, frames = rollout(
                        original, env, prompt, initial_states[index], client, seed, args.videos,
                        STEP_LIMITS[args.suite],
                    )
                    record.update(task_id=task_id, task=prompt, initial_state=index,
                                  policy_seed=args.seed, episode_seed=seed, env_seed=ENV_SEED)
                    print(json.dumps(record), file=logs, flush=True)
                    print(json.dumps(record), flush=True)
                    if frames:
                        outcome = "success" if record["success"] else "failure"
                        video = args.output / f"task{task_id:02d}_init{index:02d}_{outcome}.mp4"
                        imageio.mimwrite(video, frames, fps=10)
            finally:
                env.close()
    elapsed = time.monotonic() - started
    (args.output / "elapsed.json").write_text(json.dumps({"seconds": elapsed}))


def rollout(original, env, prompt, initial_state, client, seed, videos, step_limit):
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(10):
        obs, _, _, _ = env.step(original["LIBERO_DUMMY_ACTION"])
    actions = deque()
    frames = []
    success = False
    started = time.monotonic()
    for step in range(step_limit):
        if not actions or videos:
            image = resize(obs["agentview_image"])
        if videos:
            frames.append(image)
        if not actions:
            request = {
                "observation/image": image,
                "observation/wrist_image": resize(obs["robot0_eye_in_hand_image"]),
                "observation/state": np.concatenate([
                    obs["robot0_eef_pos"], original["_quat2axisangle"](obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ]),
                "prompt": str(prompt),
            }
            if step == 0:
                request["episode_seed"] = seed
            chunk = np.asarray(client.infer(request)["actions"])
            if chunk.shape != (10, 7) or not np.isfinite(chunk).all():
                raise ValueError(f"Invalid action chunk: {chunk.shape}")
            actions.extend(chunk[:5])
        obs, _, success, _ = env.step(actions.popleft().tolist())
        if success:
            break
    return {"success": bool(success), "steps": step + 1, "seconds": time.monotonic() - started}, frames


def resize(image):
    rotated = np.ascontiguousarray(image[::-1, ::-1])
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(rotated, 224, 224))


if __name__ == "__main__":
    main()
