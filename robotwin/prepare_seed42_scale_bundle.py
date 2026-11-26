"""Package the fixed seed-42 evaluation without changing rollout components."""

import hashlib
import json
from pathlib import Path
import tarfile


def main():
    source = Path(__file__).resolve().parent
    project = source.parent
    reference = project / "results/robotwin/spatial_seed43_scale_v1"
    frozen = reference / "tools"
    stage = project.parent / "tmp/seed42_scale_deploy"
    stage.mkdir(parents=True, exist_ok=True)
    expected = json.loads((frozen / "source-sha256.json").read_text())
    names, provenance = [], {}
    for name in ("task_runtime.py", "model_runtime.py", "serve_robotwin.py", "evaluate_robotwin.py", "runtime_env.sh",
                 "verify_seed43_scale.py", "analyze_all_results.py"):
        data = (frozen / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected[name]:
            raise ValueError("A reference runtime component changed locally")
        (stage / name).write_bytes(data)
        names.append(name)
        provenance[name] = digest
    for name in ("verify_seed42_scale.py", "run_seed42_scale.py", "run_seed42_scale.sh", "seed42-scale-protocol.json"):
        (stage / name).write_bytes((source / name).read_bytes().replace(b"\r\n", b"\n"))
        names.append(name)
    prior = json.loads((project / "results/robotwin/spatial_fresh_v1/inputs/models.json").read_text())
    models = []
    for label, original, directory in (("B42", "B42", "eval-B42"), ("C_0_01_42", "C01_42", "eval-C-0-01-42")):
        old = next(m for m in prior["conditions"] if m["label"] == original)
        models.append({"label":label,"alignment_weight":old["alignment_weight"],"training_seed":42,
                       "directory":directory,"adapter":old["adapter"],"sha256":old["sha256"],
                       "prior_evaluation":"/data/pi_robotwin_vggt/experiments/spatial_fresh_v1/"+old["directory"]})
    registry = {"reference_run":"/home/ubuntu/robotwin_evaluations/spatial_seed43_scale_v1","conditions":models}
    (stage / "models.json").write_text(json.dumps(registry, indent=2)+"\n")
    (stage / "reference-source-verification.json").write_text(json.dumps(provenance, indent=2)+"\n")
    names.extend(("models.json", "reference-source-verification.json"))
    hashes = {name:hashlib.sha256((stage/name).read_bytes()).hexdigest() for name in names}
    (stage/"source-sha256.json").write_text(json.dumps(hashes,indent=2)+"\n")
    archive = stage.parent / "seed42_scale_deploy.tar.gz"
    with tarfile.open(archive,"w:gz") as tf:
        for name in (*names,"source-sha256.json"):
            tf.add(stage/name,arcname=name)
    print(json.dumps({"archive":str(archive),"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
                      "unchanged_runtime_components":5,"reused_validation_components":2,"conditions":[m["label"] for m in models]}))


if __name__ == "__main__":
    main()
