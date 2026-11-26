"""Extract four labeled, paired head-camera comparisons from completed videos."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path("/home/ubuntu/robotwin_evaluations")
    selected = ((42, "blocks_ranking_size", 300042), (43, "blocks_ranking_size", 300042),
                (42, "stack_blocks_three", 300003), (43, "stack_blocks_three", 300001))
    files, evidence = [], []
    for seed, task, environment_seed in selected:
        directories = {"B": root / f"spatial_seed{seed}_scale_v1/eval-B{seed}",
                       "Old C": root / f"spatial_seed{seed}_scale_v1/eval-C-0-01-{seed}",
                       "New C": root / f"spatial_corrected_alignment_v1/seed{seed}/eval-C"}
        canvas = Image.new("RGB", (1280, 855), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 5), f"{task} | environment {environment_seed} | training seed {seed}", fill="black")
        draw.text((8, 24), "Video frames precede actions; final success is verified from post-action state traces.", fill="black")
        for i, (label, directory) in enumerate(directories.items()):
            row = next(json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()
                       if (json.loads(line)["task"], json.loads(line)["environment_seed"]) == (task, environment_seed))
            path = directory / row["video"]
            video = cv2.VideoCapture(str(path))
            assert video.isOpened() and int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == row["steps"]
            frames = (0, min(299, row["steps"] - 1), min(599, row["steps"] - 1), row["steps"] - 1)
            for j, frame in enumerate(frames):
                video.set(cv2.CAP_PROP_POS_FRAMES, frame)
                passed, pixels = video.read()
                assert passed and pixels.shape == (240, 960, 3)
                image = Image.fromarray(cv2.cvtColor(pixels[:, :320], cv2.COLOR_BGR2RGB))
                draw.text((j * 320 + 4, i * 270 + 49), f"{label} | action {frame + 1} | {'S' if row['success'] else 'F'}", fill="black")
                canvas.paste(image, (j * 320, i * 270 + 70))
            video.release()
            evidence.append({"training_seed": seed, "task": task, "environment_seed": environment_seed,
                             "method": label, "success": row["success"], "steps": row["steps"],
                             "video": str(path), "frames": list(frames), "video_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        name = f"{task}-{environment_seed}-train{seed}.png"
        canvas.save(args.output / name)
        files.append(name)
    report = {"passed": True, "files": files, "selected_case_conditions": 4, "videos": 12, "frames": 48,
              "selection": "Shared size-ranking recovery at state 300042 and one stack regression per seed; illustrative, not a random sample", "evidence": evidence}
    (args.output / "frame-sampling.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "evidence"}), flush=True)


if __name__ == "__main__":
    main()
