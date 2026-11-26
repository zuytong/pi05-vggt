"""Independently audit the low-weight training, raw validation and weight backups."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    text = path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        raise ValueError("A collected log has an incomplete final row")
    return [json.loads(x) for x in text.splitlines()]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    args = parser.parse_args()
    report = read(args.run/"comparison.json")
    if int((args.run/"validation.exit").read_text()) != 0 or not report["passed"]:
        raise ValueError("The lower-weight validation did not complete")
    for name,expected in read(args.run/"tools/source-sha256.json").items():
        if digest(args.run/"tools"/name) != expected:
            raise ValueError("A collected experiment source changed")
    original = (args.reference/"tools/train_robotwin.py").read_text()
    candidate = (args.run/"tools/train_low_alignment.py").read_text()
    expected = original.replace("return action + 0.1 * alignment, (action, alignment)",
                                "return action + 0.01 * alignment, (action, alignment)")
    expected = expected.replace("if step == 0 or step + 1 == args.steps:","if step + 1 == args.steps:")
    if candidate != expected:
        raise ValueError("The candidate trainer has an unapproved source difference")
    samples = lines(args.run/"validation-samples.jsonl")
    indexed = {(r["seed"],r["condition"],r["validation_index"]):r for r in samples}
    if len(samples) != 240 or len(indexed) != 240:
        raise ValueError("The common-path validation has missing or duplicate samples")
    manifest = read(args.reference/"data/manifest.json")
    means,backups = {},{}
    old_hashes = read(args.reference/"server-final-verification.json")["final_checkpoint_sha256"]
    pair_fields = ("initial_adapter_sha256","initial_projector_sha256","frozen_sha256","order_sha256",
                   "sample_sequence_sha256","dataset_manifest_sha256","seed","steps")
    for seed in (42,43):
        previous = read(args.reference/f"seed{seed}/train-C/verification.json")
        current = read(args.run/f"seed{seed}/train-C/verification.json")
        if not current["passed"] or not current["frozen_unchanged"] or current["alignment_weight"] != 0.01:
            raise ValueError("A candidate training verification failed")
        if any(current[k] != previous[k] for k in pair_fields):
            raise ValueError("The lower-weight training changed another control")
        if not math.isfinite(current["alignment_student_gradient"]) or current["alignment_student_gradient"] <= 0:
            raise ValueError("The lower-weight auxiliary objective did not reach the student")
        old_steps = lines(args.reference/f"seed{seed}/train-C/updates.jsonl")
        new_steps = lines(args.run/f"seed{seed}/train-C/updates.jsonl")
        if len(new_steps) != 500 or [r["step"] for r in new_steps] != list(range(1,501)):
            raise ValueError("A candidate training log is incomplete")
        for old,new in zip(old_steps,new_steps,strict=True):
            if any(old[k] != new[k] for k in ("step","task","episode","frame")):
                raise ValueError("The candidate used another training sequence")
            if any(not math.isfinite(new[k]) for k in ("loss","action_loss","alignment_loss","adapter_gradient","adapter_update")):
                raise ValueError("A candidate update is nonfinite")
        means[str(seed)] = {}
        for condition in ("B","C_0_1","C_0_01"):
            rows = [indexed[(seed,condition,index)] for index in range(40)]
            for index,row in enumerate(rows):
                target = manifest["samples"]["validation"][index]
                if any(row[k] != target[k] for k in ("task","episode","frame")) or not math.isfinite(row["action_loss"]):
                    raise ValueError("A validation anchor changed or has a nonfinite loss")
            value = math.fsum(r["action_loss"] for r in rows)/40
            if not math.isclose(value,report["conditions"][str(seed)][condition]["action_loss"],rel_tol=1e-12):
                raise ValueError("The independent validation mean differs")
            for task in ("stack_blocks_three","blocks_ranking_size"):
                task_rows = [r for r in rows if r["task"] == task]
                if len(task_rows) != 20:
                    raise ValueError("The per-task validation count changed")
                task_mean = math.fsum(r["action_loss"] for r in task_rows)/20
                if not math.isclose(task_mean,report["conditions"][str(seed)][condition]["by_task"][task],rel_tol=1e-12):
                    raise ValueError("A per-task validation mean differs")
            expected_hash = current["final_checkpoint_sha256"] if condition == "C_0_01" else old_hashes[("B" if condition == "B" else "C")+str(seed)]
            if report["conditions"][str(seed)][condition]["checkpoint_sha256"] != expected_hash:
                raise ValueError("Validation used an unexpected checkpoint")
            means[str(seed)][condition] = value
        checkpoint = args.weights/f"seed{seed}/train-C/adapters_0500.npz"
        if digest(checkpoint) != current["final_checkpoint_sha256"]:
            raise ValueError("A local candidate checkpoint backup failed verification")
        backups[str(seed)] = {"path":str(checkpoint.resolve()),"sha256":current["final_checkpoint_sha256"],"bytes":checkpoint.stat().st_size}
    improved = all(means[str(s)]["C_0_01"] < means[str(s)]["C_0_1"] for s in (42,43))
    near = all(means[str(s)]["C_0_01"] <= 1.1*means[str(s)]["B"] for s in (42,43))
    if report["candidate_for_fresh_case_rollout_review"] != (improved and near):
        raise ValueError("The candidate decision differs from its declared rule")
    output = {"passed":True,"training_updates_verified":1000,"validation_rows_verified":240,
              "validation_anchors":40,"validation_trajectories":20,"means":means,"weight_backups":backups,
              "candidate_for_fresh_case_rollout_review":improved and near,"new_rollout_episodes":0}
    (args.run/"independent-verification.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output),flush=True)


if __name__ == "__main__":
    main()
