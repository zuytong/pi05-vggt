"""Package byte-identical rollout components and the seed-43 expansion protocol."""

import hashlib
import json
from pathlib import Path
import tarfile


def main():
    source = Path(__file__).resolve().parent
    project = source.parent
    reference = project / "results/robotwin/spatial_fresh_v1"
    frozen = reference / "tools"
    stage = project.parent / "tmp/seed43_scale_deploy"
    stage.mkdir(parents=True, exist_ok=True)
    unchanged = ("task_runtime.py", "model_runtime.py", "serve_robotwin.py", "evaluate_robotwin.py", "runtime_env.sh")
    expected = json.loads((frozen / "source-sha256.json").read_text())
    names, provenance = [], {}
    for name in unchanged:
        data = (frozen / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected[name]:
            raise ValueError("A reference rollout component changed")
        (stage / name).write_bytes(data)
        names.append(name)
        provenance[name] = digest
    for name in ("prepare_seed43_cases.py", "verify_seed43_scale.py", "run_seed43_scale.py", "run_seed43_scale.sh",
                 "analyze_all_results.py", "seed43-scale-protocol.json"):
        (stage / name).write_bytes((source / name).read_bytes().replace(b"\r\n", b"\n"))
        names.append(name)
    root = "/data/pi_robotwin_vggt/experiments"
    prior = json.loads((reference / "inputs/models.json").read_text())
    old = json.loads((project / "results/robotwin/spatial_v1/server-final-verification.json").read_text())
    rows = []
    for label, weight, directory in (("B43", 0., "eval-B43"), ("C_0_1_43", .1, "eval-C-0-1-43"), ("C_0_01_43", .01, "eval-C-0-01-43")):
        if label == "C_0_1_43":
            adapter = f"{root}/spatial_v1/seed43/train-C/adapters_0500.npz"
            sha = old["final_checkpoint_sha256"]["C43"]
            reuse = None
        else:
            previous = next(x for x in prior["conditions"] if x["label"] == ("B43" if label == "B43" else "C01_43"))
            adapter, sha = previous["adapter"], previous["sha256"]
            reuse = f"{root}/spatial_fresh_v1/{previous['directory']}"
        rows.append({"label": label, "alignment_weight": weight, "training_seed": 43, "directory": directory,
                     "adapter": adapter, "sha256": sha, "prior_evaluation": reuse})
    registry = {"reference_run": f"{root}/spatial_fresh_v1", "conditions": rows}
    (stage / "models.json").write_text(json.dumps(registry, indent=2) + "\n")
    (stage / "reference-source-verification.json").write_text(json.dumps(provenance, indent=2) + "\n")
    names.extend(("models.json", "reference-source-verification.json"))
    hashes = {name: hashlib.sha256((stage / name).read_bytes()).hexdigest() for name in names}
    (stage / "source-sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    archive = stage.parent / "seed43_scale_deploy.tar.gz"
    with tarfile.open(archive, "w:gz") as out:
        for name in (*names, "source-sha256.json"):
            out.add(stage / name, arcname=name)
    print(json.dumps({"archive": str(archive), "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                      "unchanged_rollout_components": len(unchanged), "conditions": [r["label"] for r in rows]}))


if __name__ == "__main__":
    main()
