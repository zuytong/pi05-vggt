"""Run the predeclared old-weight comparison and fixed seed-43 case expansion."""

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.request

from verify_seed43_scale import digest, read


ROOT = Path("/data/pi_robotwin_vggt")
RUN = Path("/home/ubuntu/robotwin_evaluations/spatial_seed43_scale_v1")
TOOLS = RUN / "tools"
PROBE = ROOT / ".venv-probe/bin/python"
SIM = ROOT / ".venv-sim/bin/python"
POLICY = Path("/data/pi_libero/openpi/.venv/bin/python")
CHILDREN = set()
STARTED = time.monotonic()
DEADLINE = STARTED + 43200


def status(message):
    text = f"{datetime.now().astimezone().isoformat()} {message}\n"
    (RUN / "status.txt").write_text(text)
    print(text, end="", flush=True)


def remaining():
    value = DEADLINE - time.monotonic()
    if value <= 0:
        raise subprocess.TimeoutExpired("experiment", 43200)
    return value


def terminate(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    CHILDREN.discard(process)


def execute(command, log, simulation=False):
    environment = os.environ.copy()
    if simulation:
        environment["PYTHONPATH"] = f"{TOOLS}:/data/pi_libero/openpi/packages/openpi-client/src"
    with log.open("x") as stream:
        process = subprocess.Popen([str(x) for x in command], cwd=TOOLS, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        CHILDREN.add(process)
        try:
            code = process.wait(timeout=remaining())
        finally:
            terminate(process)
    if code != 0:
        raise RuntimeError(f"A child process exited {code}; inspect {log}")


def verify(mode, log, label=None):
    command = [PROBE, TOOLS / "verify_seed43_scale.py", "--run", RUN, mode]
    if label:
        command.append(label)
    execute(command, log)


def evaluate(model, cases, output, trials, log_prefix, resume=False):
    free = shutil.disk_usage(RUN).free
    if free < 8 * (1 << 30):
        raise ValueError("The eight-GiB result-volume reserve has been reached")
    server_log = (RUN / "logs" / f"{log_prefix}-server.log").open("x")
    process = subprocess.Popen([str(POLICY), "-u", str(TOOLS / "serve_robotwin.py"),
                                "--model-spec", str(RUN / "inputs/model-spec.json"), "--port", "8020",
                                "--adapter", model["adapter"]], cwd=TOOLS, stdout=server_log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    CHILDREN.add(process)
    try:
        ready_deadline = min(time.monotonic() + 300, DEADLINE)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while True:
            if process.poll() is not None or time.monotonic() >= ready_deadline:
                raise RuntimeError("The policy server failed its readiness check")
            try:
                with opener.open("http://127.0.0.1:8020/healthz", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(2)
        command = [SIM, "-u", TOOLS / "evaluate_robotwin.py", "--robotwin", ROOT / "sources/RoboTwin",
                   "--cases", cases, "--output", output, "--trials", str(trials), "--strategy-seed", "0"]
        if resume:
            command.append("--resume")
        execute(command, RUN / "logs" / f"{log_prefix}-eval.log", simulation=True)
    finally:
        terminate(process)
        server_log.close()


def copy_prior(source, output):
    output.mkdir()
    rows = [json.loads(x) for x in (source / "episodes.jsonl").read_text().splitlines()]
    if len(rows) != 20:
        raise ValueError("A reused evaluation does not contain twenty records")
    inventory = {}
    for row in rows:
        for field in ("video", "state_trace"):
            path = source / row[field]
            expected = digest(path)
            shutil.copyfile(path, output / row[field])
            if digest(output / row[field]) != expected:
                raise ValueError("A reused artifact failed its copy checksum")
            inventory[row[field]] = expected
    for name in ("episodes.jsonl", "verification.json"):
        shutil.copyfile(source / name, output / name)
    receipt = {"source": str(source), "source_records_sha256": digest(source / "episodes.jsonl"),
               "episodes": 20, "sha256": inventory}
    (output / "reused-records.json").write_text(json.dumps(receipt, indent=2) + "\n")


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def main():
    if (RUN / "run.exit").exists() or (RUN / "cases").exists():
        raise SystemExit("This run has already started; inspect its frozen state before resuming")
    code = 1
    lock = (ROOT / "experiments/followup.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        status("checking_frozen_inputs")
        verify("--preflight", RUN / "logs/preflight.log")
        status("screening_additional_eighty_expert_cases")
        execute([SIM, "-u", TOOLS / "prepare_seed43_cases.py", "--run", RUN], RUN / "logs/screening.log", simulation=True)
        verify("--freeze", RUN / "logs/case-freeze.log")
        registry = read(RUN / "inputs/models.json")
        old = next(m for m in registry["conditions"] if m["label"] == "C_0_1_43")
        status("evaluating_old_lambda_on_prior_twenty_cases")
        old_output = RUN / "old-lambda/eval-C-0-1-43"
        evaluate(old, RUN / "inputs/prior-cases.json", old_output, 10, "old-lambda")
        verify("--pilot", RUN / "logs/old-lambda-comparison.log")
        for model in registry["conditions"]:
            status(f"expanding_{model['label']}_to_fifty_cases_per_task")
            verify("--preflight", RUN / "logs" / f"{model['label']}-inputs.log")
            source = Path(model["prior_evaluation"]) if model["prior_evaluation"] else old_output
            output = RUN / model["directory"]
            copy_prior(source, output)
            evaluate(model, RUN / "cases/cases.json", output, 50, model["label"], resume=True)
            verify("--condition", RUN / "logs" / f"{model['label']}-verification.log", model["label"])
        status("verifying_all_three_hundred_primary_records")
        verify("--final", RUN / "logs/comparison.log")
        status("complete")
        code = 0
    except subprocess.TimeoutExpired:
        code = 124
        status("stopped_at_predeclared_twelve_hour_limit")
        traceback.print_exc()
    except BaseException as error:
        code = error.code if isinstance(error, SystemExit) and isinstance(error.code, int) else 1
        status(f"stopped_exit_{code}")
        traceback.print_exc()
    finally:
        for process in list(CHILDREN):
            terminate(process)
        (RUN / "run.exit").write_text(str(code) + "\n")
        print(json.dumps({"exit_code": code, "elapsed_seconds": time.monotonic()-STARTED}), flush=True)
        lock.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
