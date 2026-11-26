"""Build local reference sheets for matched training-seed comparisons."""

from concurrent.futures import ThreadPoolExecutor
import json

from PIL import Image, ImageDraw, ImageFont

from prepare_failure_video_audit import OUTPUT, build_sheet


def main():
    rows = json.loads((OUTPUT / "video-index.json").read_text())
    evidence_path = OUTPUT / "comparison-evidence-index.json"
    evidence = json.loads(evidence_path.read_text())
    targets = json.loads((OUTPUT / "comparison-targets.json").read_text())

    def key(row):
        return [row["training_seed"], row["policy_seed"], row["group"], row["task_id"], row["initial_state"]]

    missing = [target for target in targets if not any(key(row) == target for row in evidence)]
    selected = [next(row for row in rows if key(row) == target) for target in missing]
    with ThreadPoolExecutor(max_workers=2) as pool:
        evidence.extend(pool.map(lambda pair: build_sheet(pair[1], pair[0], "comparisons"),
                                 enumerate(selected, 904)))
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 15)
    for batch in range(0, len(selected), 3):
        canvas = Image.new("RGB", (1056, 3 * 448), "#eef2f6")
        for part, row in enumerate(evidence[4 + batch:4 + batch + 3]):
            sheet = Image.open(OUTPUT / row["sheet"])
            draw = ImageDraw.Draw(canvas)
            label = f"reference {row['case']} | train{row['training_seed']} | p{row['policy_seed']} | "
            label += f"{row['group']} | task{row['task_id']} | init{row['initial_state']} | "
            label += f"{'SUCCESS' if row['success'] else 'FAILURE'} | {row['steps']} steps"
            draw.text((5, part * 448 + 4), label, font=font, fill="black")
            indices = sorted({round(i * (len(row["review_frames"]) - 1) / 11) for i in range(12)})
            for i, source_index in enumerate(indices):
                left, top = source_index % 9 * 176, 34 + source_index // 9 * 198
                tile = sheet.crop((left, top, left + 176, top + 198))
                canvas.paste(tile, ((i % 6) * 176, part * 448 + 26 + (i // 6) * 198))
        canvas.save(OUTPUT / f"frames/comparisons/references{batch // 3:02d}.jpg", quality=94)
    print(json.dumps({"references": len(evidence), "new_sheets": len(selected)}))


if __name__ == "__main__":
    main()
