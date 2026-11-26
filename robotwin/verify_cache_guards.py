"""Exercise cache acceptance and rejection without modifying any target tensor."""

import argparse
import json
from pathlib import Path

from build_corrected_teacher import REFERENCE, verify


def rejected(path):
    try:
        verify(path)
    except AssertionError:
        return True
    raise AssertionError("An incompatible cache was accepted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    valid = verify(args.run / "data")
    assert rejected(REFERENCE)
    scratch = args.run / "audit/cache-guard-negative"
    scratch.mkdir()
    for name in ("manifest.json", "valid-patches.npy", "teacher"):
        (scratch / name).symlink_to(args.run / "data" / name, target_is_directory=name == "teacher")
    altered = json.loads((args.run / "data/teacher-verification.json").read_text())
    altered["files"][0]["sha256"] = "0" * 64
    (scratch / "teacher-verification.json").write_text(json.dumps(altered, indent=2) + "\n")
    assert rejected(scratch)
    report = {"passed": True, "corrected_cache_accepted": valid["passed"],
              "old_true_sampling_cache_rejected": True, "wrong_target_checksum_rejected": True,
              "target_tensors_modified": False, "negative_fixture": str(scratch)}
    (args.run / "audit/cache-guard-controls.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
