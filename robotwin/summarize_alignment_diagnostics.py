"""Summarize the bounded equivalence, gradient and sampling-grid audit."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    args = parser.parse_args()
    run = args.run
    equivalence,gradients,replays = [],[],{}
    for seed in (42,43):
        for mode,expected in (("equivalence",24),("gradients",40)):
            directory = run/f"seed{seed}"/mode
            verification = json.loads((directory/"verification.json").read_text())
            rows = [json.loads(x) for x in (directory/"records.jsonl").read_text().splitlines()]
            if not verification["passed"] or not verification["frozen_unchanged"] or len(rows) != expected:
                raise ValueError("A diagnostic worker is incomplete")
            (equivalence if mode == "equivalence" else gradients).extend(rows)
        replays[str(seed)] = json.loads((run/f"seed{seed}/equivalence/first-update-replay.json").read_text())
    equivalence_tables = {}
    for seed in (42,43):
        for state in ("initial","B500","C500"):
            rows = [x for x in equivalence if x["seed"] == seed and x["state"] == state]
            action_rows = [x for x in rows if "strict_actions_close" in x]
            equivalence_tables[f"{seed}_{state}"] = {"samples":len(rows),
                "strict_loss_close_count":sum(x["strict_loss_close"] for x in rows),
                "strict_gradient_close_count":sum(x["strict_gradient_close"] for x in rows),
                "strict_action_close_count":sum(x["strict_actions_close"] for x in action_rows),
                "action_samples":len(action_rows),
                "max_action_loss_abs_difference":max(x["action_loss_abs_difference"] for x in rows),
                "max_gradient_relative_l2":max(x["gradient_relative_l2"] for x in rows),
                "minimum_gradient_cosine":min(x["gradient_cosine"] for x in rows),
                "max_sampled_action_abs_difference":max(x["action_max_abs_difference"] for x in action_rows)}
    gradient_tables = {}
    for seed in (42,43):
        for state in ("initial","C500"):
            for task in ("stack_blocks_three","blocks_ranking_size","all"):
                for view in (["all"] if state == "initial" else ["all","head","left_wrist","right_wrist"]):
                    rows = [x for x in gradients if x["seed"] == seed and x["state"] == state and x["view"] == view and (task == "all" or x["task"] == task)]
                    gradient_tables[f"{seed}_{state}_{task}_{view}"] = {"samples":len(rows),
                        "median_cosine":float(np.median([x["gradient_cosine"] for x in rows])),
                        "negative_cosine_fraction":sum(x["gradient_cosine"] < 0 for x in rows)/len(rows),
                        **{f"median_weighted_norm_ratio_{weight}":float(np.median([x[f"weighted_alignment_to_action_norm_{weight}"] for x in rows])) for weight in ("0_1","0_01")},
                        **{f"sgd_adverse_direction_fraction_{weight}":sum(x[f"sgd_action_descent_ratio_{weight}"] < 0 for x in rows)/len(rows) for weight in ("0_1","0_01")}}
    student = (np.arange(16)+0.5)/16
    aligned_corners = (np.arange(16)*36/15+0.5)/37
    pixel_center = ((np.arange(16)+0.5)*37/16-0.5+0.5)/37
    difference = (aligned_corners-student)*320
    grid = {"current_teacher_resize_align_corners":True,"teacher_patch_grid":37,"student_patch_grid":16,
            "source_square_pixels":320,"student_patch_centers_normalized":student.tolist(),
            "current_pooled_teacher_centers_normalized":aligned_corners.tolist(),
            "source_pixel_offsets":difference.tolist(),"max_abs_x_offset_source_pixels":float(abs(difference).max()),
            "max_abs_y_offset_valid_rows_source_pixels":float(abs(difference[2:14]).max()),
            "align_corners_false_max_abs_center_offset":float(abs(pixel_center-student).max()),
            "scope":"Analytical patch-center coordinates; not a measurement of learned-feature receptive fields or causal rollout effects",
            "reference_targets_modified":False}
    strict = all(x["strict_loss_close"] and x["strict_gradient_close"] and x.get("strict_actions_close",True) for x in equivalence)
    result = {"passed":True,"scope":"Diagnostics completed; strict numerical equivalence is reported separately",
              "strict_equivalence_passed":strict,"equivalence_tables":equivalence_tables,
              "gradient_tables":gradient_tables,"first_update_replays":replays,"patch_grid":grid,
              "validation_samples":8,"independent_validation_trajectories":8,"training_seeds":[42,43],
              "new_rollout_episodes":0,"new_training_runs":0,"automatic_training_started":False}
    (run/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"passed":True,"strict_equivalence_passed":strict,"records":len(equivalence)+len(gradients),"grid":grid}),flush=True)


if __name__ == "__main__":
    main()
