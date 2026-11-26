"""Replay the fixed common failure once with object-state diagnostics."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

sys.path.insert(0, "/data/pi_robotwin_vggt/tools")
from task_runtime import CAMERAS, configure, create_task, encode_observation, geometry, reset_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    robotwin = Path("/data/pi_robotwin_vggt/sources/RoboTwin")
    reference = Path("/data/pi_robotwin_vggt/experiments/followup_43_v1/eval-A/episodes.jsonl")
    row = next(value for value in map(json.loads, reference.read_text().splitlines())
               if value["task"] == "pick_dual_bottles" and value["environment_seed"] == 100009)
    configure(robotwin)
    client = WebsocketClientPolicy(host="127.0.0.1", port=8020)
    environment, configuration = create_task("pick_dual_bottles")
    video = None
    started = time.perf_counter()
    trace = []
    try:
        reset_task(environment, configuration, 100009, row["case_index"])
        environment.set_instruction(instruction=row["instruction"])
        observation = environment.get_obs()
        initial, rgb = geometry(environment, "pick_dual_bottles", observation)
        np.testing.assert_allclose(initial, row["initial_geometry"], rtol=0, atol=1e-4)
        if rgb != row["initial_rgb_sha256"]:
            raise ValueError("The diagnostic replay has a different initial image")
        initial_q = [np.asarray(actor.get_pose().q) for actor in (environment.bottle1, environment.bottle2)]
        video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                                  "-video_size", "960x240", "-framerate", "10", "-i", "-", "-pix_fmt", "yuv420p",
                                  "-vcodec", "libx264", "-crf", "23", str(args.output / "replay.mp4")], stdin=subprocess.PIPE)
        chunks = 0
        with (args.output / "trace.jsonl").open("x") as stream:
            while environment.take_action_cnt < environment.step_lim and not environment.eval_success:
                raw, images = encode_observation(observation, environment, row["instruction"])
                if chunks == 0:
                    raw["episode_seed"] = row["policy_seed"]
                actions = np.asarray(client.infer(raw)["actions"])
                if actions.shape != (50, 14) or not np.isfinite(actions).all():
                    raise ValueError("The diagnostic policy returned an invalid action chunk")
                chunks += 1
                for action in actions:
                    video.stdin.write(np.concatenate([images[name] for name in CAMERAS], axis=1).tobytes())
                    environment.take_action(action, action_type="qpos")
                    observation = environment.get_obs()
                    _, images = encode_observation(observation, environment, row["instruction"])
                    objects = []
                    for index, actor in enumerate((environment.bottle1, environment.bottle2)):
                        pose = actor.get_pose()
                        point = np.asarray(actor.get_functional_point(0))[:3]
                        target = np.asarray((environment.left_target_pose, environment.right_target_pose)[index])[:2]
                        q = np.asarray(pose.q)
                        cosine = min(1.0, abs(float(np.dot(q, initial_q[index]))) / (np.linalg.norm(q) * np.linalg.norm(initial_q[index])))
                        objects.append({"center": np.asarray(pose.p).tolist(), "quaternion_wxyz": q.tolist(),
                                        "functional_point": point.tolist(), "xy_target_error": (point[:2] - target).tolist(),
                                        "height_above_success_threshold": float(point[2] - 0.89),
                                        "orientation_change_degrees": float(np.degrees(2 * np.arccos(cosine)))})
                    value = {"action": int(environment.take_action_cnt), "objects": objects,
                             "left_gripper_open": bool(environment.is_left_gripper_open()),
                             "right_gripper_open": bool(environment.is_right_gripper_open()),
                             "gripper_commands": action[[6, 13]].tolist(), "official_success": bool(environment.eval_success)}
                    stream.write(json.dumps(value) + "\n")
                    trace.append(value)
                    if environment.eval_success or environment.take_action_cnt >= environment.step_lim:
                        break
                stream.flush()
        report = {"passed": True, "same_initial_rgb": True, "policy_seed": row["policy_seed"],
                  "success": bool(environment.eval_success), "steps": len(trace), "seconds": time.perf_counter() - started,
                  "same_outcome_as_reference": bool(environment.eval_success) == row["success"] and len(trace) == row["steps"],
                  "first_orientation_change_over_60_degrees": [
                      next((value["action"] for value in trace if value["objects"][i]["orientation_change_degrees"] > 60), None)
                      for i in range(2)],
                  "maximum_functional_point_height": [max(value["objects"][i]["functional_point"][2] for value in trace) for i in range(2)],
                  "final": trace[-1], "scope": "Diagnostic replay only; not an additional benchmark case"}
    finally:
        if video is not None:
            video.stdin.close()
            if video.wait(timeout=30) != 0:
                raise RuntimeError("Diagnostic video encoding failed")
        environment.close_env()
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
