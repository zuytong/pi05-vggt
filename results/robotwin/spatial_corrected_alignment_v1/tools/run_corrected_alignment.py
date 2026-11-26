"""Run fixed corrected-cache training and the inherited paired evaluation catalog."""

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


ROOT = Path("/data/pi_robotwin_vggt")
RUN = Path("/home/ubuntu/robotwin_evaluations/spatial_corrected_alignment_v1")
TOOLS = RUN / "tools"
POLICY = Path("/data/pi_libero/openpi/.venv/bin/python")
PROBE = ROOT / ".venv-probe/bin/python"
SIM = ROOT / ".venv-sim/bin/python"
CHILDREN = set()
STARTED = time.monotonic()
DEADLINE = STARTED + 28800


def status(value):
    text = f"{datetime.now().astimezone().isoformat()} {value}\n"
    (RUN / "status.txt").write_text(text)
    print(text, end="", flush=True)


def remaining():
    value = DEADLINE - time.monotonic()
    if value <= 0:
        raise subprocess.TimeoutExpired("experiment", 28800)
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
        raise RuntimeError(f"Child exited {code}; inspect {log}")


def verify(mode, seed=None):
    command = [PROBE, TOOLS / "verify_corrected_alignment.py", "--run", RUN, "--mode", mode]
    if seed is not None:
        command.extend(("--seed", str(seed)))
    execute(command, RUN / "logs" / f"verify-{mode}{'-'+str(seed) if seed is not None else ''}.log")


def evaluate(seed):
    if shutil.disk_usage(RUN).free < 8 * (1 << 30):
        raise ValueError("The result-volume free-space reserve was reached")
    adapter = RUN / f"seed{seed}/train-C/adapters_0500.npz"
    log = (RUN / "logs" / f"server-{seed}.log").open("x")
    process = subprocess.Popen([str(POLICY), "-u", str(TOOLS / "serve_robotwin.py"),
                                "--model-spec", str(RUN / "inputs/model-spec.json"), "--port", "8020",
                                "--adapter", str(adapter)], cwd=TOOLS, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    CHILDREN.add(process)
    try:
        ready_deadline = min(time.monotonic() + 300, DEADLINE)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while True:
            if process.poll() is not None or time.monotonic() >= ready_deadline:
                raise RuntimeError("The policy server failed readiness")
            try:
                with opener.open("http://127.0.0.1:8020/healthz", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(2)
        execute([SIM, "-u", TOOLS / "evaluate_robotwin.py", "--robotwin", ROOT / "sources/RoboTwin",
                 "--cases", RUN / "inputs/cases.json", "--output", RUN / f"seed{seed}/eval-C",
                 "--trials", "50", "--strategy-seed", "0"], RUN / "logs" / f"eval-{seed}.log", simulation=True)
    finally:
        terminate(process)
        log.close()


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def main():
    if (RUN / "run.exit").exists() or any((RUN / f"seed{s}/train-C").exists() for s in (42, 43)):
        raise SystemExit("This experiment already started; inspect existing artifacts before any continuation")
    code = 1
    lock = (ROOT / "experiments/followup.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        status("verifying_all_audit_launch_gates")
        verify("gates")
        for seed in (42, 43):
            status(f"training_corrected_C{seed}_500_updates")
            execute([POLICY, "-u", TOOLS / "train_corrected_alignment.py", "--model-spec", RUN / "inputs/model-spec.json",
                     "--dataset", RUN / "data", "--output", RUN / f"seed{seed}/train-C", "--group", "C",
                     "--steps", "500", "--seed", str(seed)], RUN / "logs" / f"train-{seed}.log")
            verify("training", seed)
        status("comparing_all_six_checkpoints_on_forty_validation_anchors")
        execute([POLICY, "-u", TOOLS / "validate_corrected_alignment.py", "--run", RUN], RUN / "logs/validation.log")
        for seed in (42, 43):
            status(f"evaluating_corrected_C{seed}_fifty_cases_per_task")
            evaluate(seed)
            verify("evaluation", seed)
        status("verifying_all_paired_results")
        verify("final")
        status("complete")
        code = 0
    except subprocess.TimeoutExpired:
        code = 124
        status("stopped_at_eight_hour_limit")
        traceback.print_exc()
    except BaseException as error:
        code = error.code if isinstance(error, SystemExit) and isinstance(error.code, int) else 1
        status(f"stopped_exit_{code}")
        traceback.print_exc()
    finally:
        for process in list(CHILDREN):
            terminate(process)
        (RUN / "run.exit").write_text(str(code) + "\n")
        print(json.dumps({"exit_code": code, "elapsed_seconds": time.monotonic() - STARTED}), flush=True)
        lock.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
