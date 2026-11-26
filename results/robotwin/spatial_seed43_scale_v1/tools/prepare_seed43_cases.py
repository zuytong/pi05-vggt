"""Extend the frozen ten-case catalogs using expert feasibility alone."""

import argparse
import json
from pathlib import Path
import time

from task_runtime import TASKS, catalog_digest, configure, create_task, geometry, reset_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    root = Path("/data/pi_robotwin_vggt")
    prior = json.loads((run / "inputs/prior-cases.json").read_text())
    if not prior["passed"] or catalog_digest(prior["cases"]) != prior["case_catalog_sha256"]:
        raise ValueError("The prior case catalog changed")
    output = run / "cases"
    output.mkdir()
    configure(root / "sources/RoboTwin")
    from eval_policy_xpolicylab import build_instruction

    cases, skipped = [], []
    started = time.perf_counter()
    with (output / "screening.jsonl").open("x") as logs:
        for task in TASKS:
            kept = [c for c in prior["cases"] if c["task"] == task]
            if [c["environment_seed"] for c in kept] != list(range(300000, 300010)):
                raise ValueError("The prior ten seeds differ from the declared extension")
            cases.extend(kept)
            environment, configuration = create_task(task)
            accepted = len(kept)
            try:
                for seed in range(300010, 300510):
                    tic = time.perf_counter()
                    try:
                        reset_task(environment, configuration, seed, accepted)
                        initial, rgb_hash = geometry(environment, task, environment.get_obs())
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
                    if accepted == 50:
                        break
                if accepted != 50:
                    raise ValueError("Expert screening exhausted its declared seed budget")
            finally:
                environment.close_env()
    report = {"passed": True, "cases": cases, "skipped": skipped, "seconds": time.perf_counter() - started,
              "prior_case_catalog_sha256": prior["case_catalog_sha256"], "case_catalog_sha256": catalog_digest(cases)}
    (output / "cases.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": True, "cases": len(cases), "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
