"""Recount corrected-cache outcomes and summarize every completed RoboTwin group."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from analyze_all_results import compare, load_condition
from analyze_seed43_scale import check_condition, lines, read
from analyze_two_seed_scale import pool, summarize


TASKS = ("stack_blocks_three", "blocks_ranking_size")
METHODS = ("B", "old_C", "corrected_C")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tables(groups, keys):
    result = {}
    for task in (*TASKS, "all"):
        selected = sorted(k for k in keys if task == "all" or k[0] == task)
        result[task] = {"episodes_per_condition": len(selected),
                       "successes": {label: sum(rows[k]["success"] for k in selected) for label, rows in groups.items()}}
    return result


def small(results, locations, catalog, spatial):
    value = read(catalog)
    assert hashlib.sha256(json.dumps(value["cases"], sort_keys=True).encode()).hexdigest() == value["case_catalog_sha256"]
    cases = {(c["task"], c["environment_seed"]): c for c in value["cases"]}
    groups = {name: load_condition(directory, cases, spatial)[0] for name, directory in locations.items()}
    output = {}
    for task in (*dict.fromkeys(k[0] for k in cases), "all"):
        selected = [k for k in cases if task == "all" or k[0] == task]
        output[task] = {"episodes_per_condition": len(selected),
                       "successes": {name: sum(rows[k]["success"] for k in selected) for name, rows in groups.items()}}
    return output, groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    results = run.parent
    assert int((run / "run.exit").read_text()) == 0
    assert read(run / "server-final-independent-verification.json")["passed"]
    assert read(run / "final-local-collection-verification.json")["passed"]
    catalog = read(run / "inputs/cases.json")
    assert digest(run / "inputs/cases.json") == read(run / "protocol.json")["case_file_sha256"]
    assert hashlib.sha256(json.dumps(catalog["cases"], sort_keys=True).encode()).hexdigest() == catalog["case_catalog_sha256"]
    cases = {(c["task"], c["environment_seed"]): c for c in catalog["cases"]}
    assert len(cases) == 100
    groups, audits, locations = {}, {}, {}
    canonical = []
    for seed in (42, 43):
        groups[seed], audits[seed], locations[seed] = {}, {}, {}
        paths = {"B": results / f"spatial_seed{seed}_scale_v1" / f"eval-B{seed}",
                 "old_C": results / f"spatial_seed{seed}_scale_v1" / f"eval-C-0-01-{seed}",
                 "corrected_C": run / f"seed{seed}/eval-C"}
        if seed == 43:
            paths["C_0_1"] = results / "spatial_seed43_scale_v1/eval-C-0-1-43"
        for method, directory in paths.items():
            groups[seed][method], audits[seed][method] = check_condition(directory, cases)
            locations[seed][method] = directory
            canonical.append((f"{method}_{seed}" if method == "C_0_1" else f"{method}{seed}", directory, groups[seed][method]))
        control = read(run / f"seed{seed}/training-controls.json")
        new = read(run / f"seed{seed}/train-C/verification.json")
        old = read(results / f"spatial_low_alignment_v1/seed{seed}/train-C/verification.json")
        assert control["passed"] and control["paired_controls_match"] and new["steps"] == 500
        for key in ("initial_adapter_sha256", "initial_projector_sha256", "frozen_sha256", "order_sha256", "sample_sequence_sha256", "dataset_manifest_sha256"):
            assert new[key] == old[key], (seed, key)

    by_seed = {str(s): tables(g, cases) for s, g in groups.items()}
    server = read(run / "comparison.json")
    for seed in (42, 43):
        for task in (*TASKS, "all"):
            expected = server["conditions"][str(seed)][task]["successes"]
            assert {k: by_seed[str(seed)][task]["successes"][k] for k in METHODS} == expected

    partitions = {"all_100_states": sorted(cases),
                  "prior_20_states": sorted(k for k, c in cases.items() if c["case_index"] < 10),
                  "additional_80_states": sorted(k for k, c in cases.items() if c["case_index"] >= 10)}
    paired, pooled = {}, {}
    for i, (partition, keys) in enumerate(partitions.items()):
        paired[partition], pooled[partition] = {}, {}
        for reference in ("B", "old_C"):
            label = f"corrected_C_minus_{reference}"
            alias = {s: {"B": g[reference], "C_0_01": g["corrected_C"]} for s, g in groups.items()}
            pooled[partition][label] = pool(alias, keys, 20261125 + i)
            paired[partition][label] = {str(s): summarize(g[reference], g["corrected_C"], keys, 20261126 + i + s)
                                        for s, g in groups.items()}
            if partition == "all_100_states":
                original = server[f"corrected_C_vs_{reference}_paired_two_seed_summary"]
                for task in (*TASKS, "all"):
                    assert pooled[partition][label][task]["successes"] == original[task]["successes"]
                    np.testing.assert_allclose(pooled[partition][label][task]["paired_case_bootstrap_95_percent_interval_pp"],
                                               original[task]["paired_case_bootstrap_95_percent_interval_pp"], atol=1e-9)

    failure_summary, failed = {}, []
    for seed, group in groups.items():
        for method, rows in group.items():
            label = f"{method}_{seed}" if method == "C_0_1" else f"{method}{seed}"
            current = []
            for key, row in rows.items():
                if not row["success"]:
                    a = audits[seed][method][key]
                    item = {"condition": label, "task": key[0], "environment_seed": key[1], "steps": row["steps"], **a,
                            "video": os.path.relpath(locations[seed][method] / row["video"], run).replace("\\", "/")}
                    current.append(item)
                    failed.append(item)
            failure_summary[label] = {"failed_episodes": len(current),
                "geometry_never_satisfied": sum(x["geometry_satisfied_actions"] == 0 for x in current),
                "geometry_reached_without_full_success": sum(x["geometry_satisfied_actions"] > 0 for x in current),
                "final_geometry_satisfied_only_grippers_fail": sum(all(v for k, v in x["final_checks"].items() if not k.endswith("gripper_open")) for x in current),
                "object_origin_below_0_65m": sum(x["first_object_origin_below_0_65m"] is not None for x in current),
                "final_failed_predicates": dict(Counter(k for x in current for k in x["final_failed_checks"]))}

    clean_locations = {"A": results / "followup_43_v1/eval-A", "B42": results / "pilot_v1/eval-B",
                       "C42": results / "pilot_v1/eval-C", "D42": results / "pilot_v1/eval-D",
                       "B43": results / "followup_43_v1/eval-B", "C43": results / "followup_43_v1/eval-C"}
    clean, clean_groups = small(results, clean_locations, results / "followup_43_v1/inputs/cases.json", False)
    spatial_locations = {"A": results / "spatial_v1/eval-A", **{f"{g}{s}": results / f"spatial_v1/seed{s}/eval-{g}" for s in (42, 43) for g in "BC"}}
    spatial, spatial_groups = small(results, spatial_locations, results / "spatial_v1/cases/cases.json", True)
    fresh_A = results / "spatial_fresh_v1/eval-A"
    prior_cases = {k: c for k, c in cases.items() if c["case_index"] < 10}
    fresh_A_rows, _ = load_condition(fresh_A, prior_cases, True)
    prior_groups = {"A": fresh_A_rows, **{(f"{m}_{s}" if m == "C_0_1" else f"{m}{s}"): {k: rows[k] for k in prior_cases}
                    for s, group in groups.items() for m, rows in group.items()}}
    history = {"dual_bottles_and_bowls_50_updates": clean, "original_spatial_20_states_500_updates": spatial,
               "current_catalog_prior_20_states_500_updates": tables(prior_groups, prior_cases)}
    canonical.extend((f"clean_{label}", clean_locations[label], rows) for label, rows in clean_groups.items())
    canonical.extend((f"original_spatial_{label}", spatial_locations[label], rows) for label, rows in spatial_groups.items())
    canonical.append(("fresh_A", fresh_A, fresh_A_rows))
    all_states = set()
    records = 0
    inputs = []
    for name, directory, rows in canonical:
        records += len(rows)
        all_states.update(rows)
        inputs.append({"condition": name, "episodes": len(rows), "episode_log": os.path.relpath(directory / "episodes.jsonl", results).replace("\\", "/"),
                       "sha256": digest(directory / "episodes.jsonl")})
    assert records == 940 and len(all_states) == 140
    output = {"passed": True, "analyzed_at": datetime.now().astimezone().isoformat(), "new_episodes": 200,
              "latest_expanded_records": 700, "unique_initial_states_latest": 100, "technical_errors": 0,
              "by_training_seed": by_seed, "pooled": pooled, "per_seed_paired": paired,
              "failure_summary": failure_summary, "failures": failed, "historical_tables": history,
              "distinct_primary_records_all_stages": records, "unique_initial_states_all_stages": len(all_states),
              "canonical_inputs": inputs, "scope": "RoboTwin only. No pooling across task sets or catalogs. Paired-case intervals are conditional on these fixed checkpoints, not training-population intervals."}
    (run / "corrected-analysis.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    write_cases(run, cases, groups, audits, locations)
    print(json.dumps({k: output[k] for k in ("passed", "new_episodes", "distinct_primary_records_all_stages", "unique_initial_states_all_stages", "failure_summary")}, ensure_ascii=False))


def write_cases(run, cases, groups, audits, locations):
    columns = ((42, "B"), (42, "old_C"), (42, "corrected_C"), (43, "B"), (43, "C_0_1"), (43, "old_C"), (43, "corrected_C"))
    text = ["# Paired RoboTwin videos", "", "All seven columns share the same one hundred initial states and policy sampling seeds.", "",
            "| Task | Environment seed | B42 | Old C .01 42 | Corrected C42 | B43 | C .1 43 | Old C .01 43 | Corrected C43 |",
            "|---|---:|---|---|---|---|---|---|---|"]
    for key in sorted(cases):
        cells = []
        for seed, method in columns:
            row = groups[seed][method][key]
            video = os.path.relpath(locations[seed][method] / row["video"], run).replace("\\", "/")
            cells.append(f"[{'success' if row['success'] else 'failure'}; {row['steps']} actions]({video})")
        text.append(f"| {key[0]} | {key[1]} | " + " | ".join(cells) + " |")
    text += ["", "## Corrected-model failures", "", "Final predicates are reconstructed from post-action state traces. Videos contain pre-action frames.", "",
             "| Training seed | Task | Environment seed | Final failed predicates | Geometry ever satisfied | Object origin below 0.65 m |", "|---:|---|---:|---|---|---|"]
    for seed in (42, 43):
        for key, row in sorted(groups[seed]["corrected_C"].items()):
            if row["success"]:
                continue
            a = audits[seed]["corrected_C"][key]
            video = os.path.relpath(locations[seed]["corrected_C"] / row["video"], run).replace("\\", "/")
            text.append(f"| {seed} | {key[0]} | [{key[1]}]({video}) | {', '.join(a['final_failed_checks'])} | {a['geometry_satisfied_actions'] > 0} | {a['first_object_origin_below_0_65m'] is not None} |")
    (run / "corrected-case-tables.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
