"""Prepare dense local evidence for every failed training-seed-43 rollout."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from PIL import Image, ImageDraw, ImageFont


REPO = Path(__file__).resolve().parent
ROOT = REPO.parent
OUTPUT = ROOT / "PI_Video_Audit_20261119"
FFMPEG = ROOT.parent / "codex-pet-deps/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"


def read_catalog():
    rows = []
    for training_seed in (42, 43):
        for policy_seed in (0, 1):
            for group in ("B", "D"):
                if training_seed == 43:
                    folder = REPO / f"results/long/train43_bd/{group}-seed{policy_seed}"
                    prefix = f"eval-seed{policy_seed}-{group}"
                    archive = ROOT / "VGGT_Backup_20261118_train43_BD/long-train43-bd-20261118.tar.gz"
                elif group == "B":
                    label = ("formal", "seed1")[policy_seed]
                    folder = REPO / f"results/long/{label}/B"
                    prefix = f"experiments/long_v1/eval-{label}-B"
                    archive = ROOT / "VGGT_Backup_20261117/long.tar.gz"
                else:
                    folder = REPO / f"results/long/position/D-seed{policy_seed}"
                    prefix = f"eval-position-seed{policy_seed}-D"
                    archive = ROOT / "VGGT_Backup_20261118_position_D/long-position-20261118.tar.gz"
                for line in (folder / "episodes.jsonl").read_text().splitlines():
                    row = json.loads(line)
                    outcome = "success" if row["success"] else "failure"
                    filename = f"task{row['task_id']:02d}_init{row['initial_state']:02d}_{outcome}.mp4"
                    rows.append({**row, "training_seed": training_seed, "group": group,
                                 "archive": str(archive), "archive_member": f"{prefix}/{filename}",
                                 "video": f"videos/train{training_seed}/seed{policy_seed}/{group}/{filename}"})
    assert len(rows) == 4000
    return rows


def extract_selected(rows):
    failed_keys = {(row["policy_seed"], row["task_id"], row["initial_state"]) for row in rows if not row["success"]}
    selected = [row for row in rows if (row["policy_seed"], row["task_id"], row["initial_state"]) in failed_keys]
    archives = sorted({row["archive"] for row in selected})

    def extract(archive):
        wanted = {row["archive_member"]: row for row in selected if row["archive"] == archive}
        found = set()
        with tarfile.open(archive, "r|gz") as stream:
            for member in stream:
                if member.name not in wanted:
                    continue
                assert member.isfile() and member.size > 0
                row = wanted[member.name]
                target = OUTPUT / row["video"]
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                row["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                found.add(member.name)
        assert found == set(wanted), (archive, set(wanted) - found)
        print(json.dumps({"archive": archive, "videos_extracted": len(found)}), flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(extract, archives))
    return selected


def build_sheet(row, case, prefix="failures"):
    video = OUTPUT / row["video"]
    raw = subprocess.run([
        str(FFMPEG), "-v", "error", "-threads", "1", "-i", str(video),
        "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], capture_output=True, check=True).stdout
    size = 224 * 224 * 3
    count, remainder = divmod(len(raw), size)
    assert remainder == 0 and count == row["steps"]
    indices = sorted(set(range(0, count, 10)) | {count - 1})
    width, height, columns = 176, 198, 9
    image = Image.new("RGB", (width * columns, 34 + ((len(indices) + columns - 1) // columns) * height), "#eef2f6")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 17)
    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 13)
    draw.text((6, 6), f"case {case:03d} | train {row['training_seed']} | task {row['task_id']:02d} | "
              f"policy {row['policy_seed']} | {row['group']} | init {row['initial_state']:02d} | "
              f"{'SUCCESS' if row['success'] else 'FAILURE'} | {count} steps", fill="black", font=title_font)
    for index, frame in enumerate(indices):
        left, top = (index % columns) * width, 34 + (index // columns) * height
        draw.text((left + 5, top + 2), f"f{frame:03d}", fill="black", font=font)
        tile = Image.frombytes("RGB", (224, 224), raw[frame * size:(frame + 1) * size])
        image.paste(tile.resize((width, width), Image.Resampling.LANCZOS), (left, top + 21))
    path = OUTPUT / f"frames/{prefix}/case{case:03d}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=94)
    return {**row, "case": case, "decoded_frames": count, "review_frames": indices,
            "sheet": str(path.relative_to(OUTPUT))}


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows = read_catalog()
    selected = extract_selected(rows)
    (OUTPUT / "rollout-catalog.json").write_text(json.dumps(rows, indent=2) + "\n")
    (OUTPUT / "video-index.json").write_text(json.dumps(selected, indent=2) + "\n")
    failures = sorted((row for row in selected if row["training_seed"] == 43 and not row["success"]),
                      key=lambda row: (row["task_id"], row["policy_seed"], row["group"], row["initial_state"]))
    assert len(failures) == 110 and all(row["steps"] == 520 for row in failures)
    with ThreadPoolExecutor(max_workers=2) as pool:
        evidence = list(pool.map(lambda item: build_sheet(item[1], item[0]), enumerate(failures)))
    (OUTPUT / "failure-evidence-index.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({"current_failures": len(evidence), "videos_selected": len(selected),
                      "decoded_failure_frames": sum(row["decoded_frames"] for row in evidence)}), flush=True)


if __name__ == "__main__":
    main()
