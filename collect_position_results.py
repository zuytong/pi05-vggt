"""Collect, verify, and summarize the approved Long position experiment."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import time


REMOTE = "/data/pi_vggt_sf/experiments/long_v1"
ARCHIVE = "/data/pi_vggt_sf/backups/long-position-20261118.tar.gz"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "pi-vggt"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def remote(command, timeout=60):
    result = subprocess.run(SSH + [command], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"SSH exited {result.returncode}")
    return result.stdout


def probe():
    source = """
import json
from pathlib import Path
p = Path('/data/pi_vggt_sf/experiments/long_v1')
exit_path = p / 'logs/position.exit'
counts = {}
for seed in (0, 1):
    path = p / f'eval-position-seed{seed}-D/episodes.jsonl'
    counts[str(seed)] = len(path.read_text().splitlines()) if path.exists() else 0
print(json.dumps({'exit_code': int(exit_path.read_text()) if exit_path.exists() else None, 'episodes': counts}))
"""
    return json.loads(remote("python3 -c " + shlex.quote(source)))


def download(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    for attempt in range(5):
        result = subprocess.run([
            "scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            f"pi-vggt:{source}", str(partial),
        ], capture_output=True, text=True, timeout=1800)
        if result.returncode == 0:
            partial.replace(target)
            return
        time.sleep(min(2 ** attempt, 16))
    raise RuntimeError(f"Download failed: {source}: {result.stderr.strip()}")


def render_report(result, destination):
    pooled = result["pooled"]
    low, high = pooled["initial_state_bootstrap_95_pp"]
    c_rate, d_rate = pooled["C_successes"] / 10, pooled["D_successes"] / 10
    if low > 0:
        conclusion = "本次配对的汇总区间高于 0，支持该位置编码配置在当前训练权重和固定初态上的正向效果。下一步可讨论独立训练种子的验证。"
    elif high < 0:
        conclusion = "本次配对的汇总区间低于 0，当前位置编码配置在这份权重和固定初态上出现下降。下一步宜先讨论是否保留该改动。"
    else:
        conclusion = "本次配对的汇总区间包含 0，当前数据还不能确认位置编码带来稳定的提升。下一步可结合每个种子和失败翻转讨论是否值得追加实验。"
    lines = [
        "# LIBERO-Long：D 组位置编码对照", "", datetime.now().astimezone().isoformat(), "",
        f"**两种子汇总：C {pooled['C_successes']}/1,000（{c_rate:.1f}%），D {pooled['D_successes']}/1,000（{d_rate:.1f}%）。D−C 为 {pooled['delta_pp']:+.1f} 个百分点，初态配对 95% 区间 [{low:+.1f}，{high:+.1f}]。**", "",
        conclusion, "",
        "| 策略种子 | C 成功 | D 成功 | D−C（百分点） | C 失败→D 成功 | C 成功→D 失败 | 配对 95% 区间 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for seed, row in result["by_policy_seed"].items():
        interval = row["paired_bootstrap_95_pp"]
        lines.append(f"| {seed} | {row['C_successes']}/500 | {row['D_successes']}/500 | {row['delta_pp']:+.1f} | {row['C_to_D_improvement']} | {row['C_to_D_regression']} | [{interval[0]:+.1f}，{interval[1]:+.1f}] |")
    lines += ["", "## 每项任务", "", "| 任务 | C seed 0 | D seed 0 | C seed 1 | D seed 1 | 合计净成功数变化 |", "|---|---:|---:|---:|---:|---:|"]
    for task in range(10):
        first = result["by_policy_seed"]["0"]["tasks"][str(task)]
        second = result["by_policy_seed"]["1"]["tasks"][str(task)]
        delta = first["D_successes"] + second["D_successes"] - first["C_successes"] - second["C_successes"]
        lines.append(f"| {task:02d} · {first['prompt']} | {first['C_successes']} | {first['D_successes']} | {second['C_successes']} | {second['D_successes']} | {delta:+d} |")
    lines += [
        "", "## 核对与适用范围", "",
        "D 从与 C 相同的原始 pi05_libero 重新训练。训练种子 42、1,000 步、训练样本与顺序、LoRA 初始化、动作噪声、优化器、rank 16、Gemma 第 14 个 block 和 λ=0.1 均沿用 C。新增项为教师特征上的二维正余弦位置编码，比例 0.1；与固定作者实现逐元素核对的最大差异为 0。位置表不会在推理时额外运行 VGGT。",
        "", "两个策略种子各覆盖全部 500 个相同初态，环境种子、逐回合策略种子及任务文本已逐条核对。汇总区间在任务内按初态重采样，同一初态的两个策略种子始终保留为一组。两次策略采样复测不等于两次独立训练。结果也不直接证明三维几何或历史记忆能力发生变化。",
        "", "训练日志、位置编码记录、逐回合数据、服务器退出码和本地独立复算结果均已保存。[两种子配对统计](position-two-seed-comparison.json) · [收集校验记录](collection-verification.json) · [训练配对核对](training/paired-training-verification.json) · [现有 B/C 录像诊断](../video_diagnosis/现有录像诊断.md)",
        "", "后续实验由用户与助手共同审阅后决定。本轮没有额外启动其他训练种子、参数搜索或 RoboTwin 实验。", "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")


def collect(repo, backup):
    result_dir = repo / "results/long/position"
    members = [
        "formal-D", "position.npy", "position.verification.json", "position-two-seed-comparison.json",
        "eval-position-seed0-D", "eval-position-seed1-D", "train_goal.py", "prepare_position.py",
        "compare_position.py", "run_goal.sh", "logs/train-formal-D.log", "logs/prepare-position.log",
        "logs/position.log", "logs/position.exit", "logs/eval-position-seed0-D.log",
        "logs/eval-position-seed1-D.log", "logs/serve-position-seed0-D.log", "logs/serve-position-seed1-D.log",
    ]
    build = (
        "set -eu; mkdir -p /data/pi_vggt_sf/backups; "
        f"test -f {REMOTE}/logs/position.exit; test \"$(cat {REMOTE}/logs/position.exit)\" = 0; "
        f"if ! test -f {ARCHIVE}; then tar -C {REMOTE} -czf {ARCHIVE}.part "
        + " ".join(shlex.quote(name) for name in members)
        + f"; mv {ARCHIVE}.part {ARCHIVE}; fi; sha256sum {ARCHIVE}; "
        + f"cd {REMOTE}; sha256sum formal-C/adapters_1000.npz formal-D/adapters_1000.npz position.npy"
    )
    checksums = remote(build, timeout=900).splitlines()
    hashes = {line.split(maxsplit=1)[1].strip(): line.split()[0] for line in checksums if len(line.split()) == 2}
    if hashes.get("formal-C/adapters_1000.npz") != "11dfc986260f43dbc069ccfb2bf03d0210f82420103bfe5e2117635fc03522e7":
        raise ValueError("The C control checkpoint changed")
    configuration = json.loads((result_dir / "experiment-configuration.json").read_text())
    if hashes.get("formal-D/adapters_1000.npz") != configuration["D_checkpoint_sha256"]:
        raise ValueError("The locked D checkpoint changed")
    archive = backup / Path(ARCHIVE).name
    download(ARCHIVE, archive)
    assert digest(archive) == hashes[ARCHIVE], "Archive checksum differs"
    mappings = {
        "position.verification.json": "position.verification.json",
        "position-two-seed-comparison.json": "position-two-seed-comparison.json",
        "formal-D/verification.json": "training/verification.json",
        "logs/train-formal-D.log": "training/train-formal-D.log",
        "logs/prepare-position.log": "prepare-position.log",
        "logs/position.exit": "position.exit",
    }
    for seed in (0, 1):
        for name in ("episodes.jsonl", "elapsed.json"):
            mappings[f"eval-position-seed{seed}-D/{name}"] = f"D-seed{seed}/{name}"
    embedded_hashes = {}
    videos = set()
    extracted = set()
    with tarfile.open(archive, "r:gz") as stream:
        for item in stream:
            if item.name.endswith(".mp4") and item.name.startswith("eval-position-seed"):
                assert item.isfile() and item.name not in videos
                videos.add(item.name)
            if item.name in mappings:
                assert item.isfile()
                target = result_dir / mappings[item.name]
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(item) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                extracted.add(item.name)
            if item.name in ("formal-D/adapters_1000.npz", "position.npy"):
                assert item.isfile()
                with stream.extractfile(item) as source:
                    embedded_hashes[item.name] = hashlib.file_digest(source, "sha256").hexdigest()
    assert extracted == set(mappings)
    assert embedded_hashes == {name: hashes[name] for name in embedded_hashes}
    assert len(embedded_hashes) == 2
    expected_videos = set()
    for seed in (0, 1):
        rows = [json.loads(line) for line in (result_dir / f"D-seed{seed}/episodes.jsonl").read_text().splitlines()]
        for row in rows:
            outcome = "success" if row["success"] else "failure"
            expected_videos.add(f"eval-position-seed{seed}-D/task{row['task_id']:02d}_init{row['initial_state']:02d}_{outcome}.mp4")
    assert videos == expected_videos and len(videos) == 1000
    scratch = repo.parent / "tmp/position-local-verification"
    for seed, label in ((0, "formal"), (1, "seed1")):
        for destination, source in (
            (f"eval-{label}-C", repo / f"results/long/{label}/C/episodes.jsonl"),
            (f"eval-position-seed{seed}-D", result_dir / f"D-seed{seed}/episodes.jsonl"),
        ):
            folder = scratch / destination
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, folder / "episodes.jsonl")
    recomputed = scratch / "comparison.json"
    subprocess.run([sys.executable, str(repo / "compare_position.py"), str(scratch), str(recomputed)], check=True)
    result = json.loads((result_dir / "position-two-seed-comparison.json").read_text())
    assert result == json.loads(recomputed.read_text()), "Local recomputation differs from server"
    verification = {
        "status": "passed", "collected_at": datetime.now().astimezone().isoformat(),
        "server_exit_code": 0, "episodes_per_seed": {"0": 500, "1": 500},
        "archive": str(archive), "archive_sha256": digest(archive),
        "remote_archive": ARCHIVE, "C_checkpoint_sha256": hashes["formal-C/adapters_1000.npz"],
        "D_checkpoint_sha256": embedded_hashes["formal-D/adapters_1000.npz"],
        "position_sha256": embedded_hashes["position.npy"], "local_recomputation_identical": True,
        "archived_videos_matched_to_episode_logs": len(videos),
    }
    (result_dir / "collection-verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    (backup / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    (backup / "README.md").write_text(
        "# Long D position experiment incremental backup\n\n"
        "Restore the base server using VGGT_Backup_20261117 and the pi05 baseline migration backup. "
        "Then unpack long-position-20261118.tar.gz into /data/pi_vggt_sf/experiments/long_v1. "
        "The archive contains both D checkpoints, the position table, 1,000 rollout videos, episode logs, "
        "source scripts, verification receipts, and the final C/D comparison. "
        "C teacher caches and all baseline weights are reused from the earlier backups. "
        "verification.json records SHA-256 hashes checked against the server.\n", encoding="utf-8")
    early_copy = backup / "formal-D/adapters_1000.npz"
    if early_copy.exists() and digest(early_copy) == embedded_hashes["formal-D/adapters_1000.npz"]:
        early_copy.unlink()
    render_report(result, result_dir / "LIBERO-Long_位置编码对照汇报.md")
    return verification


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    backup = repo.parent / "VGGT_Backup_20261118_position_D"
    backup.mkdir(exist_ok=True)
    status_path = backup / "collection-status.json"
    if args.probe:
        print(json.dumps(probe()), flush=True)
        return
    deadline = time.monotonic() + 6 * 3600
    while True:
        try:
            status = probe()
            status["checked_at"] = datetime.now().astimezone().isoformat()
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            print(json.dumps(status), flush=True)
            if status["exit_code"] is not None:
                if status["exit_code"] != 0:
                    raise ValueError(f"Server experiment failed: {status}")
                try:
                    verification = collect(repo, backup)
                except Exception as error:
                    status_path.write_text(json.dumps({"collection": "failed", "error": str(error)}) + "\n")
                    raise
                status_path.write_text(json.dumps({"collection": "completed", **verification}, indent=2) + "\n")
                print(json.dumps(verification), flush=True)
                return
        except (subprocess.TimeoutExpired, RuntimeError, OSError) as error:
            status_path.write_text(json.dumps({"collection": "retrying", "error": str(error)}) + "\n")
            print(f"Retrying: {error}", flush=True)
            if not args.wait:
                raise
        if not args.wait or time.monotonic() > deadline:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
