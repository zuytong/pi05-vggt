"""Screen feasible seeds once with the official expert before model evaluation."""

import argparse
import json
from pathlib import Path
import time
import traceback

from task_runtime import catalog_digest, configure, create_task, geometry, reset_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    configure(args.robotwin)
    from eval_policy_xpolicylab import build_instruction

    cases = []
    skipped = []
    started = time.perf_counter()
    with (args.output / "screening.jsonl").open("x") as logs:
        for task in ("pick_dual_bottles", "stack_bowls_two"):
            environment, configuration = create_task(task)
            accepted = 0
            try:
                for seed in range(100000, 100100):
                    tic = time.perf_counter()
                    try:
                        reset_task(environment, configuration, seed, accepted)
                        observation = environment.get_obs()
                        initial, rgb_hash = geometry(environment, task, observation)
                        info = environment.play_once()
                        feasible = bool(environment.plan_success and environment.check_success())
                        if feasible:
                            instruction = build_instruction(configuration, info, "seen", 10, seed)
                            cases.append({"task": task, "environment_seed": seed, "case_index": accepted,
                                          "instruction": instruction, "initial_geometry": initial.tolist(),
                                          "initial_rgb_sha256": rgb_hash, "expert_success": True})
                            accepted += 1
                        else:
                            skipped.append({"task": task, "environment_seed": seed, "reason": "expert_failed"})
                    except Exception as error:
                        if "unstable" not in type(error).__name__.lower():
                            raise
                        feasible = False
                        skipped.append({"task": task, "environment_seed": seed, "reason": type(error).__name__})
                    finally:
                        environment.close_env()
                    record = {"task": task, "seed": seed, "expert_success": feasible,
                              "accepted": accepted, "seconds": time.perf_counter() - tic}
                    logs.write(json.dumps(record) + "\n")
                    logs.flush()
                    print(json.dumps(record), flush=True)
                    if accepted == 10:
                        break
                if accepted != 10:
                    raise ValueError("Unable to find ten expert-feasible cases within the screening budget")
            finally:
                environment.close_env()
    report = {"passed": True, "cases": cases, "skipped": skipped, "seconds": time.perf_counter() - started}
    report["case_catalog_sha256"] = catalog_digest(cases)
    (args.output / "cases.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in ("cases", "skipped")}), flush=True)


if __name__ == "__main__":
    main()
