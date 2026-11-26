"""Stop the owned spatial workers after A finishes, preserving all artifacts."""

from datetime import datetime, timedelta
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time


RUN = Path("/data/pi_robotwin_vggt/experiments/spatial_v1")


def stop_session(name, expected_script):
    result=subprocess.run(["tmux","list-panes","-t",name,"-F","#{pane_pid}"],capture_output=True,text=True)
    if result.returncode!=0:
        return []
    roots={int(value) for value in result.stdout.split()}
    table={}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid!=os.getuid():
                continue
            status=(path/"status").read_text()
            parent=int(next(line.split()[1] for line in status.splitlines() if line.startswith("PPid:")))
            table[int(path.name)]=(parent,(path/"cmdline").read_bytes())
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
    if any(expected_script.encode() not in table.get(pid,(None,b""))[1] for pid in roots):
        raise ValueError("A named session is running an unexpected command")
    targets=set(roots)
    while True:
        children={pid for pid,(parent,args) in table.items() if parent in targets}
        if children<=targets:
            break
        targets|=children
    stopped=[]
    for pid in sorted(targets,reverse=True):
        try:
            os.kill(pid,signal.SIGTERM)
            stopped.append(pid)
        except ProcessLookupError:
            pass
    subprocess.run(["tmux","kill-session","-t",name],capture_output=True)
    return stopped


def main():
    request=json.loads((RUN/"stop-after-A.request.json").read_text())
    if request["allow_BC_training"] or not request["queued_continuation_cancelled"]:
        raise ValueError("The user pause request is missing its training cancellation")
    deadline=datetime.fromisoformat("2026-11-21T22:47:01+08:00")+timedelta(hours=4,minutes=2)
    complete=False
    reason="baseline_stopped_before_completion"
    while True:
        path=RUN/"eval-A/verification.json"
        if path.exists():
            verification=json.loads(path.read_text())
            if verification["passed"] and verification["episodes"]==20:
                complete=True
                reason="user_requested_pause_after_A"
                break
        if (RUN/"spatial.exit").exists():
            break
        if datetime.now().astimezone()>deadline:
            reason="baseline_wait_deadline_reached"
            break
        time.sleep(5)
    stopped={}
    stopped["queued_continuation"]=stop_session("robotwin_spatial_resume","resume_spatial_v1.sh")
    # The original evaluator closes its video before writing verification.json.
    if complete:
        for _ in range(20):
            if (RUN/"spatial.exit").exists():
                break
            time.sleep(0.5)
    stopped["original_worker"]=stop_session("robotwin_spatial","run_spatial_v1.sh")
    stopped["range_download"]=stop_session("robotwin_spatial_data_ranges","run_data_ranges.sh")
    stopped["legacy_download"]=stop_session("robotwin_spatial_data_retry","retry_spatial_data.sh")
    result={"passed":False,"paused_at":datetime.now().astimezone().isoformat(),"reason":reason,
            "baseline_completed":complete,"owned_processes_stopped":stopped,
            "artifacts_preserved":True,"future_training_requires_user_resume":True}
    if complete:
        specification=importlib.util.spec_from_file_location("spatial_frozen_verifier",RUN/"tools/verify_spatial.py")
        verifier=importlib.util.module_from_spec(specification)
        specification.loader.exec_module(verifier)
        catalog=json.loads((RUN/"cases/cases.json").read_text())
        cases={(row["task"],row["environment_seed"]):row for row in catalog["cases"]}
        records=verifier.records(RUN/"eval-A",cases)
        result.update(passed=True,episodes=len(records),successes=sum(row["success"] for row in records.values()),
                      by_task={task:{"episodes":10,"successes":sum(row["success"] for key,row in records.items() if key[0]==task)}
                               for task in ("stack_blocks_three","blocks_ranking_size")})
    training=[str(path.relative_to(RUN)) for path in RUN.glob("seed*") if path.is_dir()]
    result["no_training_started"]=not training
    if training:
        result.update(passed=False,unexpected_training_paths=training)
    active=[]
    for name in ("robotwin_spatial","robotwin_spatial_resume","robotwin_spatial_data_ranges","robotwin_spatial_data_retry"):
        if subprocess.run(["tmux","has-session","-t",name],capture_output=True).returncode==0:
            active.append(name)
    result["remaining_owned_sessions"]=active
    if active:
        result["passed"]=False
    (RUN/"pause-verification.json").write_text(json.dumps(result,indent=2)+"\n")
    status="paused_after_A_at_user_request" if result["passed"] else "stopped_pause_requires_review"
    (RUN/"status.txt").write_text(f"{result['paused_at']} {status}\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
