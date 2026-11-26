"""Build frame-indexed review sheets from archived LIBERO videos."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads((args.evidence / "index.json").read_text())
    failures = sorted((row for row in rows if not row["success"]),
                      key=lambda row: (row["task_id"], row["policy_seed"], row["group"], row["initial_state"]))
    args.output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(args.font), 15)
    width, height = 176, 212
    record_size = 224 * 224 * 3

    def decode(row):
        path = args.evidence / row["video"]
        decoded = subprocess.run([
            str(args.ffmpeg), "-v", "error", "-threads", "1", "-i", str(path),
            "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], capture_output=True, check=True).stdout
        count, remainder = divmod(len(decoded), record_size)
        if remainder or count != row["steps"]:
            raise ValueError(f"Frame count differs from rollout steps: {path}")
        indices = [min(index, count - 1) for index in (0, 120, 240, 330, 430, 519)]
        images = [
            Image.frombytes("RGB", (224, 224), decoded[index * record_size:(index + 1) * record_size])
            for index in indices
        ]
        return row, indices, images

    evidence = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        decoded = list(pool.map(decode, failures))
    for offset in range(0, len(decoded), 4):
        page = decoded[offset:offset + 4]
        sheet = Image.new("RGB", (6 * width, len(page) * height), "#eef2f6")
        draw = ImageDraw.Draw(sheet)
        name = f"failures_{offset // 4:02d}.jpg"
        for index, (row, indices, images) in enumerate(page):
            top = index * height
            title = (f"case {offset + index:02d} | task {row['task_id']:02d} | "
                     f"seed {row['policy_seed']} | {row['group']} | init {row['initial_state']:02d}")
            draw.text((5, top + 3), title, fill="black", font=font)
            for column, (frame, image) in enumerate(zip(indices, images, strict=True)):
                left = column * width
                draw.text((left + 4, top + 20), f"frame {frame}", fill="black", font=font)
                sheet.paste(image.resize((width, width), Image.Resampling.LANCZOS), (left, top + 36))
            evidence.append({
                **row, "case": offset + index, "sheet": name, "row": index,
                "reviewed_frames": indices, "decoded_frames": row["steps"],
            })
        sheet.save(args.output / name, quality=94)
    (args.output / "evidence-index.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Decoded {len(evidence)} failed videos into {len(decoded) // 4} review sheets")


if __name__ == "__main__":
    main()
