"""Enforce frozen inputs and paired controls for the corrected-cache experiment."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from build_corrected_teacher import verify as verify_cache


REFERENCE = Path("/data/pi_robotwin_vggt/experiments/spatial_v1")
LOW = REFERENCE.parent / "spatial_low_alignment_v1"
OLD_EVAL = Path("/home/ubuntu/robotwin_evaluations")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for value in iter(lambda: stream.read(8 << 20), b""):
            h.update(value)
    return h.hexdigest()


def controls(run):
    for name, expected in read(run / "inputs/input-lock.json")["sha256"].items():
        assert digest(Path(name)) == expected, name
    assert digest(run / "inputs/cases.json") == read(run / "protocol.json")["case_file_sha256"]
    report = verify_cache(run / "data")
    assert report["cache_report_sha256"] == read(run / "inputs/input-lock.json")["teacher_cache_report_sha256"]
    return report


def gates(run):
    controls(run)
    assert (run / "audit/cpu.exit").read_text().strip() == "0"
    assert (run / "audit/gpu.exit").read_text().strip() == "0"
    names = ("raw-controls.json", "preprocessing-controls.json", "cache-guard-controls.json",
             "gpu-controls-seed42.json", "gpu-controls-seed43.json")
    for name in names:
        assert read(run / "audit" / name)["passed"], name
    return {"passed": True, "checks": list(names), "reviewed_before_training": True,
            "only_learning_change": "Teacher interpolation align_corners=True to False", "alignment_weight": 0.01}


def training(run, seed):
    controls(run)
    folder = run / f"seed{seed}/train-C"
    report = read(folder / "verification.json")
    prior = read(LOW / f"seed{seed}/train-C/verification.json")
    fields = ("seed", "steps", "initial_adapter_sha256", "initial_projector_sha256", "frozen_sha256",
              "order_sha256", "sample_sequence_sha256", "dataset_manifest_sha256")
    assert report["passed"] and report["frozen_unchanged"]
    assert all(report[k] == prior[k] for k in fields)
    assert report["alignment_student_gradient"] > 0
    rows = [json.loads(x) for x in (folder / "updates.jsonl").read_text().splitlines()]
    old_rows = [json.loads(x) for x in (LOW / f"seed{seed}/train-C/updates.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == list(range(1, 501))
    for new, old in zip(rows, old_rows, strict=True):
        assert all(new[k] == old[k] for k in ("step", "task", "episode", "frame"))
        assert all(np.isfinite(new[k]) for k in ("loss", "action_loss", "alignment_loss", "adapter_gradient", "adapter_update"))
        assert np.isclose(new["loss"], new["action_loss"] + .01 * new["alignment_loss"], atol=2e-7, rtol=1e-5)
        assert new["adapter_update"] > 0
    checkpoint = folder / "adapters_0500.npz"
    report.update(alignment_weight=.01, align_corners=False, final_checkpoint_sha256=digest(checkpoint),
                  teacher_cache_report_sha256=digest(run / "data/teacher-verification.json"),
                  matched_old_C_controls=True, checkpoint_retention="Fixed final update 500")
    (folder / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return {"passed": True, "seed": seed, "steps": 500, "checkpoint_sha256": digest(checkpoint),
            "validation_action_loss": report["validation_action_loss"], "paired_controls_match": True}


def evaluations(run, seed=None):
    from analyze_all_results import compare
    from verify_seed42_scale import combined
    from verify_seed43_scale import records

    controls(run)
    catalog = read(run / "inputs/cases.json")
    cases = {(c["task"], c["environment_seed"]): c for c in catalog["cases"]}
    assert len(cases) == 100
    result = {}
    grouped_B, grouped_old = {}, {}
    for number in ((seed,) if seed is not None else (42, 43)):
        new = records(run / f"seed{number}/eval-C", cases, video_probe=True)
        original = OLD_EVAL / f"spatial_seed{number}_scale_v1"
        old_C_dir = "eval-C-0-01-42" if number == 42 else "eval-C-0-01-43"
        base = records(original / f"eval-B{number}", cases)
        old = records(original / old_C_dir, cases)
        table = {}
        for task in ("stack_blocks_three", "blocks_ranking_size", "all"):
            keys = sorted(k for k in cases if task == "all" or k[0] == task)
            table[task] = {"episodes_per_condition": len(keys),
                "successes": {"B": sum(base[k]["success"] for k in keys), "old_C": sum(old[k]["success"] for k in keys),
                              "corrected_C": sum(new[k]["success"] for k in keys)},
                "corrected_C_minus_B": compare(base, new, keys), "corrected_C_minus_old_C": compare(old, new, keys)}
        result[str(number)] = table
        grouped_B[number] = {"B": base, "C_0_01": new}
        grouped_old[number] = {"B": old, "C_0_01": new}
    value = {"passed": True, "verified_at": datetime.now().astimezone().isoformat(), "conditions": result,
             "new_rollout_episodes": 100 if seed is not None else 200, "unique_initial_states": 100,
             "technical_errors": 0, "case_catalog_sha256": catalog["case_catalog_sha256"]}
    if seed is None:
        value["corrected_C_vs_B_paired_two_seed_summary"] = combined(grouped_B, cases)
        value["corrected_C_vs_old_C_paired_two_seed_summary"] = combined(grouped_old, cases)
        value["paired_summary_method_aliases"] = {"B": "Reference named by summary title", "C_0_01": "Corrected C, lambda=0.01"}
        value["interpretation"] = "Exploratory comparison on the previously observed one-hundred-state catalog; not a new held-out benchmark"
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mode", choices=("gates", "training", "evaluation", "final"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43))
    args = parser.parse_args()
    if args.mode in ("training", "evaluation") and args.seed is None:
        parser.error("A seed is required")
    if args.mode == "gates":
        result, name = gates(args.run), "launch-verification.json"
    elif args.mode == "training":
        result, name = training(args.run, args.seed), f"seed{args.seed}/training-controls.json"
    else:
        result = evaluations(args.run, args.seed if args.mode == "evaluation" else None)
        name = f"seed{args.seed}/evaluation-controls.json" if args.mode == "evaluation" else "comparison.json"
    (args.run / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
