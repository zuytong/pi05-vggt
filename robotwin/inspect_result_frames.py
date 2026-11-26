"""Extract synchronized camera frames for the paired pilot failure review."""

import argparse
import io
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw


def frame(path, index):
    encoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path),
                                       "-vf", f"select=eq(n\\,{index})", "-frames:v", "1",
                                       "-f", "image2pipe", "-vcodec", "png", "-"])
    return Image.open(io.BytesIO(encoded)).convert("RGB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    groups = {group: [json.loads(line) for line in (args.run / f"eval-{group}/episodes.jsonl").read_text().splitlines()]
              for group in "BCD"}
    for task, seed in (("stack_bowls_two", 100004), ("stack_bowls_two", 100009), ("pick_dual_bottles", 100009)):
        canvas = Image.new("RGB", (960, 3 * 268), "white")
        draw = ImageDraw.Draw(canvas)
        for index, group in enumerate("BCD"):
            row = next(value for value in groups[group] if value["task"] == task and value["environment_seed"] == seed)
            image = frame(args.run / f"eval-{group}" / row["video"], row["steps"] - 1)
            y = index * 268
            draw.text((5, y + 5), f"{group} | {task} | seed {seed} | success={row['success']} | steps={row['steps']}", fill="black")
            canvas.paste(image, (0, y + 28))
        canvas.save(args.output / f"{task}-{seed}-endpoints.png")
        row = next(value for value in groups["B"] if value["task"] == task and value["environment_seed"] == seed)
        indices = [0, 100, 200, row["steps"] - 1]
        canvas = Image.new("RGB", (960, 4 * 268), "white")
        draw = ImageDraw.Draw(canvas)
        for index, step in enumerate(indices):
            image = frame(args.run / "eval-B" / row["video"], step)
            y = index * 268
            draw.text((5, y + 5), f"B | {task} | seed {seed} | action frame {step}", fill="black")
            canvas.paste(image, (0, y + 28))
        canvas.save(args.output / f"{task}-{seed}-B-timeline.png")
    print("PAIRED_FAILURE_FRAMES_EXTRACTED")


if __name__ == "__main__":
    main()
