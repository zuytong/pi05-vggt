"""Build an isolated two-task runtime without modifying earlier experiments."""

import hashlib
import json
from pathlib import Path
import tarfile


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("The established runtime no longer matches the reviewed adaptation")
    return text.replace(old, new)


def main():
    source = Path(__file__).resolve().parent
    stage = source.parents[1] / "tmp/spatial_v1_deploy"
    stage.mkdir(parents=True, exist_ok=True)
    names = ["task_runtime.py", "prepare_cases.py", "evaluate_robotwin.py", "model_runtime.py",
             "serve_robotwin.py", "train_robotwin.py", "runtime_env.sh", "prepare_data.py",
             "export_samples.py", "cache_teacher.py", "probe_teacher.py", "verify_data_interface.py",
             "spatial-v1-protocol.json", "diagnose_common_bottle.py", "verify_spatial.py", "run_spatial_v1.sh"]
    hashes = {}
    for name in names:
        text = (source / name).read_text(encoding="utf-8")
        if name == "task_runtime.py":
            text = replace_once(text, 'CAMERAS = (', 'TASKS = ("stack_blocks_three", "blocks_ranking_size")\n\nCAMERAS = (')
            text = replace_once(text, 'names = ("bottle1", "bottle2") if task == "pick_dual_bottles" else ("bowl1", "bowl2")',
                                'if task not in TASKS:\n        raise ValueError("Unknown spatial task")\n    names = ("block1", "block2", "block3")')
        if name in ("prepare_cases.py", "evaluate_robotwin.py"):
            text = replace_once(text, 'from task_runtime import ', 'from task_runtime import TASKS, ')
            old = '("pick_dual_bottles", "stack_bowls_two")'
            expected = 1 if name == "prepare_cases.py" else 3
            if text.count(old) != expected:
                raise ValueError("Unexpected task list occurrences")
            text = text.replace(old, "TASKS")
        if name == "prepare_cases.py":
            text = replace_once(text, 'range(100000, 100100)', 'range(200000, 200100)')
        if name == "evaluate_robotwin.py":
            helper = '''def object_state(environment):
    return {"objects": [np.asarray(getattr(environment, f"block{i}").get_pose().p).tolist() for i in (1, 2, 3)],
            "grippers_open": [bool(environment.is_left_gripper_open()), bool(environment.is_right_gripper_open())]}


'''
            text = replace_once(text, 'def main():', helper + 'def main():')
            anchor = '                    chunks = 0\n'
            replacement = '''                    trace_path = args.output / f"{task}-{seed}.states.jsonl"
                    if args.resume and trace_path.exists():
                        interrupted_trace = trace_path.with_suffix(trace_path.suffix + ".interrupted")
                        if interrupted_trace.exists():
                            raise FileExistsError("An interrupted trace backup already exists")
                        trace_path.rename(interrupted_trace)
                    trace_stream = trace_path.open("x")
                    record["state_trace"] = trace_path.name
                    chunks = 0
'''
            text = replace_once(text, anchor, replacement)
            text = replace_once(text, '                        environment.set_instruction(instruction=case["instruction"])',
                                '                        if environment.step_lim != 1200:\n                            raise ValueError("The official action budget changed")\n                        environment.set_instruction(instruction=case["instruction"])')
            text = replace_once(text, '                        if difference > 1e-4:',
                                '                        if rgb_hash != case["initial_rgb_sha256"]:\n                            raise ValueError("The initial image differs from the frozen expert case")\n                        if difference > 1e-4:')
            text = replace_once(text, '                                environment.take_action(action, action_type="qpos")',
                                '                                environment.take_action(action, action_type="qpos")\n                                trace_stream.write(json.dumps({"action": int(environment.take_action_cnt), **object_state(environment)}) + "\\n")')
            text = replace_once(text, '                        video.stdin.close()',
                                '                        trace_stream.close()\n                        video.stdin.close()')
        payload = text.replace("\r\n", "\n").encode()
        if name.endswith(".py"):
            compile(payload, name, "exec")
        (stage / name).write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    sources = json.loads((source / "sources.json").read_text())
    sources["huggingface"]["files"] = [
        {"path": "dataset/stack_blocks_three/demo_clean.zip", "size_bytes": 937479510,
         "sha256": "39b52a471bbaca4f8ab19ecb6550e27976829db98d85a7404b4dc36c8d06da85"},
        {"path": "dataset/blocks_ranking_size/demo_clean.zip", "size_bytes": 872909162,
         "sha256": "53877a55e1f42b3a9ce625995417291bce12789726ddc9d4cc1ab4a708cf411e"}]
    payload = (json.dumps(sources, indent=2) + "\n").encode()
    (stage / "sources.json").write_bytes(payload)
    hashes["sources.json"] = hashlib.sha256(payload).hexdigest()
    (stage / "source-sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    archive = stage.parent / "spatial_v1_deploy.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in [*hashes, "source-sha256.json"]:
            tar.add(stage / name, arcname=name)
    print(json.dumps({"archive": str(archive), "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                      "size_bytes": archive.stat().st_size, "source_files": len(hashes)}))


if __name__ == "__main__":
    main()
