"""Evaluate the frozen expert-feasible cases with paired policy sampling seeds."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

from task_runtime import TASKS, CAMERAS, catalog_digest, configure, create_task, encode_observation, geometry, reset_task


def object_state(environment):
    return {"objects": [np.asarray(getattr(environment, f"block{i}").get_pose().p).tolist() for i in (1, 2, 3)],
            "grippers_open": [bool(environment.is_left_gripper_open()), bool(environment.is_right_gripper_open())]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--strategy-seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    configure(args.robotwin)
    catalog = json.loads(args.cases.read_text())
    cases = catalog["cases"]
    if catalog_digest(cases) != catalog["case_catalog_sha256"] or not catalog["passed"]:
        raise ValueError("The case catalog failed integrity verification")
    client = WebsocketClientPolicy(host="127.0.0.1", port=args.port)
    records = []
    episode_path = args.output / "episodes.jsonl"
    if args.resume:
        text = episode_path.read_text()
        if text and not text.endswith("\n"):
            raise ValueError("Cannot resume a partially written episode record")
        records = [json.loads(line) for line in text.splitlines()]
        expected = {(case["task"], case["environment_seed"]): case for case in cases}
        completed = set()
        for record in records:
            key = (record["task"], record["environment_seed"])
            if key in completed or key not in expected or record["technical_error"]:
                raise ValueError("Existing evaluation contains duplicate, unknown, or technically failed cases")
            task_index = TASKS.index(record["task"])
            seed = int(np.random.SeedSequence([args.strategy_seed, task_index, record["environment_seed"]]).generate_state(1)[0])
            if record["instruction"] != expected[key]["instruction"] or record["policy_seed"] != seed:
                raise ValueError("The resumed case instruction or sampling seed differs")
            if not (args.output / record["video"]).is_file():
                raise ValueError("A completed case is missing its video")
            completed.add(key)
        print(json.dumps({"status": "resuming", "completed_episodes": len(records)}), flush=True)
    else:
        completed = set()
    started = time.perf_counter()
    with episode_path.open("a" if args.resume else "x") as logs:
        for task_index, task in enumerate(TASKS):
            selected = [case for case in cases if case["task"] == task][:args.trials]
            if len(selected) != args.trials:
                raise ValueError("Not enough fixed cases for the requested trial count")
            selected = [case for case in selected if (task, case["environment_seed"]) not in completed]
            if not selected:
                continue
            environment, configuration = create_task(task)
            try:
                for case in selected:
                    tic = time.perf_counter()
                    seed = case["environment_seed"]
                    policy_seed = int(np.random.SeedSequence([args.strategy_seed, task_index, seed]).generate_state(1)[0])
                    record = {"task": task, "environment_seed": seed, "case_index": case["case_index"],
                              "strategy_seed": args.strategy_seed, "policy_seed": policy_seed,
                              "instruction": case["instruction"], "success": False, "technical_error": None}
                    filename = f"{task}-{seed}.mp4"
                    if args.resume and (args.output / filename).exists():
                        unfinished = args.output / (filename + ".interrupted")
                        if unfinished.exists():
                            raise FileExistsError("An interrupted video backup already exists")
                        (args.output / filename).rename(unfinished)
                    video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                                              "-pixel_format", "rgb24", "-video_size", "960x240", "-framerate", "10",
                                              "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "23",
                                              str(args.output / filename)], stdin=subprocess.PIPE)
                    trace_path = args.output / f"{task}-{seed}.states.jsonl"
                    if args.resume and trace_path.exists():
                        interrupted_trace = trace_path.with_suffix(trace_path.suffix + ".interrupted")
                        if interrupted_trace.exists():
                            raise FileExistsError("An interrupted trace backup already exists")
                        trace_path.rename(interrupted_trace)
                    trace_stream = trace_path.open("x")
                    record["state_trace"] = trace_path.name
                    chunks = 0
                    infer_seconds = 0
                    try:
                        reset_task(environment, configuration, seed, case["case_index"])
                        if environment.step_lim != 1200:
                            raise ValueError("The official action budget changed")
                        environment.set_instruction(instruction=case["instruction"])
                        observation = environment.get_obs()
                        initial, rgb_hash = geometry(environment, task, observation)
                        difference = float(np.max(np.abs(initial - np.asarray(case["initial_geometry"]))))
                        record.update(initial_geometry=initial.tolist(), geometry_max_abs_difference=difference,
                                      initial_rgb_sha256=rgb_hash)
                        if rgb_hash != case["initial_rgb_sha256"]:
                            raise ValueError("The initial image differs from the frozen expert case")
                        if rgb_hash != case["initial_rgb_sha256"]:
                            raise ValueError("Initial RGB does not match the frozen case")
                        if difference > 1e-4:
                            raise ValueError("Initial task geometry does not match the frozen case")
                        while environment.take_action_cnt < environment.step_lim and not environment.eval_success:
                            raw, images = encode_observation(observation, environment, case["instruction"])
                            if chunks == 0:
                                raw["episode_seed"] = policy_seed
                            begin_infer = time.perf_counter()
                            actions = np.asarray(client.infer(raw)["actions"])
                            infer_seconds += time.perf_counter() - begin_infer
                            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                                raise ValueError("Invalid policy action chunk")
                            chunks += 1
                            for action in actions:
                                video.stdin.write(np.concatenate([images[camera] for camera in CAMERAS], axis=1).tobytes())
                                environment.take_action(action, action_type="qpos")
                                trace_stream.write(json.dumps({"action": int(environment.take_action_cnt), **object_state(environment)}) + "\n")
                                observation = environment.get_obs()
                                _, images = encode_observation(observation, environment, case["instruction"])
                                if environment.eval_success or environment.take_action_cnt >= environment.step_lim:
                                    break
                        record.update(success=bool(environment.eval_success), steps=int(environment.take_action_cnt),
                                      step_limit=int(environment.step_lim), action_chunks=chunks,
                                      inference_seconds=infer_seconds,
                                      termination="success" if environment.eval_success else "step_limit")
                    except Exception:
                        record["technical_error"] = traceback.format_exc()
                    finally:
                        trace_stream.close()
                        video.stdin.close()
                        code = video.wait(timeout=30)
                        environment.close_env(clear_cache=(case["case_index"] + 1) % 5 == 0)
                    if code != 0:
                        record["technical_error"] = (record["technical_error"] or "") + f"\nVideo encoder exited {code}"
                    record.update(seconds=time.perf_counter() - tic, video=filename)
                    logs.write(json.dumps(record) + "\n")
                    logs.flush()
                    records.append(record)
                    print(json.dumps({key: value for key, value in record.items() if key != "initial_geometry"}), flush=True)
                    if record["technical_error"]:
                        raise RuntimeError("Evaluation stopped after a recorded technical error")
            finally:
                environment.close_env()
    report = {"passed": True, "episodes": len(records), "successes": sum(record["success"] for record in records),
              "by_task": {task: {"successes": sum(record["success"] for record in records if record["task"] == task),
                                  "episodes": sum(record["task"] == task for record in records)}
                          for task in TASKS},
              "case_catalog_sha256": catalog["case_catalog_sha256"], "seconds": sum(record["seconds"] for record in records),
              "resumed": args.resume, "current_invocation_seconds": time.perf_counter() - started}
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
