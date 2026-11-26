"""Package unchanged rollout components and a new predeclared case seed range."""

import hashlib
import json
from pathlib import Path
import tarfile


def main():
    source = Path(__file__).resolve().parent
    project = source.parent
    stage = project.parent/"tmp/fresh_spatial_v1_deploy"
    stage.mkdir(parents=True,exist_ok=True)
    reference = project/"results/robotwin/spatial_v1"
    frozen = reference/"tools"
    old_hashes = json.loads((frozen/"source-sha256.json").read_text())
    unchanged = ("task_runtime.py","model_runtime.py","serve_robotwin.py","evaluate_robotwin.py","runtime_env.sh","verify_spatial.py")
    provenance = {}
    for name in unchanged:
        data = (frozen/name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != old_hashes[name]:
            raise ValueError("A reference rollout component changed locally")
        (stage/name).write_bytes(data)
        provenance[name] = digest
    original = (frozen/"prepare_cases.py").read_text()
    if original.count("range(200000, 200100)") != 1:
        raise ValueError("The reference screening implementation no longer matches")
    current = original.replace("range(200000, 200100)","range(300000, 300100)")
    compile(current,"prepare_cases.py","exec")
    (stage/"prepare_cases.py").write_bytes(current.encode())
    for name in ("fresh-spatial-protocol.json","verify_fresh_spatial.py","run_fresh_spatial.sh"):
        (stage/name).write_bytes((source/name).read_bytes().replace(b"\r\n",b"\n"))
    old = json.loads((reference/"server-final-verification.json").read_text())
    low = json.loads((project/"results/robotwin/spatial_low_alignment_v1/comparison.json").read_text())
    if not low["passed"] or not low["candidate_for_fresh_case_rollout_review"]:
        raise ValueError("The lower-weight candidate did not pass its declared validation gate")
    root = "/data/pi_robotwin_vggt"
    registry = {"reference_run":f"{root}/experiments/spatial_v1",
                "candidate_run":f"{root}/experiments/spatial_low_alignment_v1",
                "conditions":[{"label":"A","adapter":None,"sha256":None,"directory":"eval-A","training_seed":None,"alignment_weight":None}]}
    for seed in (42,43):
        registry["conditions"].append({"label":f"B{seed}","adapter":f"{root}/experiments/spatial_v1/seed{seed}/train-B/adapters_0500.npz",
            "sha256":old["final_checkpoint_sha256"][f"B{seed}"],"directory":f"eval-B{seed}","training_seed":seed,"alignment_weight":0.0})
        registry["conditions"].append({"label":f"C01_{seed}","adapter":f"{root}/experiments/spatial_low_alignment_v1/seed{seed}/train-C/adapters_0500.npz",
            "sha256":low["conditions"][str(seed)]["C_0_01"]["checkpoint_sha256"],"directory":f"eval-C01-{seed}","training_seed":seed,"alignment_weight":0.01})
    (stage/"models.json").write_text(json.dumps(registry,indent=2)+"\n")
    provenance["screening_delta"] = "Only range(200000, 200100) changes to range(300000, 300100)"
    (stage/"reference-source-verification.json").write_text(json.dumps(provenance,indent=2)+"\n")
    names = [*unchanged,"prepare_cases.py","fresh-spatial-protocol.json","verify_fresh_spatial.py","run_fresh_spatial.sh","models.json","reference-source-verification.json"]
    hashes = {name:hashlib.sha256((stage/name).read_bytes()).hexdigest() for name in names}
    (stage/"source-sha256.json").write_text(json.dumps(hashes,indent=2)+"\n")
    archive = stage.parent/"fresh_spatial_v1_deploy.tar.gz"
    with tarfile.open(archive,"w:gz") as out:
        for name in [*names,"source-sha256.json"]:
            out.add(stage/name,arcname=name)
    print(json.dumps({"archive":str(archive),"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
                      "unchanged_rollout_components":len(unchanged),"conditions":[x["label"] for x in registry["conditions"]]}))


if __name__ == "__main__":
    main()
