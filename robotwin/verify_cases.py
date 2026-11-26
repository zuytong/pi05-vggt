"""Replay the catalog before loading a model and verify initial geometry."""

import argparse
import json
from pathlib import Path

import numpy as np

from task_runtime import configure, create_task, geometry, reset_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure(args.robotwin)
    catalog = json.loads(args.cases.read_text())
    records = []
    for task in ("pick_dual_bottles", "stack_bowls_two"):
        environment, configuration = create_task(task)
        try:
            for case in [value for value in catalog["cases"] if value["task"] == task]:
                reset_task(environment, configuration, case["environment_seed"], case["case_index"])
                actual, rgb = geometry(environment, task, environment.get_obs())
                delta = float(np.max(np.abs(actual - np.asarray(case["initial_geometry"]))))
                record = {"task": task, "seed": case["environment_seed"], "geometry_max_abs_difference": delta,
                          "initial_rgb_matches": rgb == case["initial_rgb_sha256"]}
                records.append(record)
                print(json.dumps(record), flush=True)
                environment.close_env(clear_cache=(case["case_index"] + 1) % 5 == 0)
                if delta > 1e-4:
                    raise ValueError("A fixed case did not replay within the initial geometry tolerance")
        finally:
            environment.close_env()
    args.output.write_text(json.dumps({"passed": True, "cases": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
