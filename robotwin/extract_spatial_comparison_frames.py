"""Extract labeled head-camera samples for the paired spatial regressions."""

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    directories = {"A": args.run/"eval-A", "B42": args.run/"seed42/eval-B", "C42": args.run/"seed42/eval-C"}
    records = {label:{(x["task"],x["environment_seed"]):x for x in map(json.loads,(path/"episodes.jsonl").read_text().splitlines())}
               for label,path in directories.items()}
    files = []
    for task,seed in (("stack_blocks_three",200004),("stack_blocks_three",200010),
                      ("blocks_ranking_size",200002),("blocks_ranking_size",200006)):
        canvas = Image.new("RGB",(1280,3*270+45),"white")
        draw = ImageDraw.Draw(canvas)
        draw.text((8,5),f"{task} | environment seed {seed} | head camera",fill="black")
        draw.text((8,23),"Video frames precede actions; final object predicates use the post-action state trace.",fill="black")
        for row,(label,directory) in enumerate(directories.items()):
            record = records[label][(task,seed)]
            video = cv2.VideoCapture(str(directory/record["video"]))
            if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != record["steps"]:
                raise ValueError("Unexpected video frame count")
            indices = (0,min(299,record["steps"]-1),min(599,record["steps"]-1),record["steps"]-1)
            for column,index in enumerate(indices):
                video.set(cv2.CAP_PROP_POS_FRAMES,index)
                passed,pixels = video.read()
                if not passed or pixels.shape != (240,960,3):
                    raise ValueError("A selected contact-sheet frame could not be decoded")
                image = Image.fromarray(cv2.cvtColor(pixels[:,:320],cv2.COLOR_BGR2RGB))
                x,y = column*320,45+row*270
                draw.text((x+4,y+4),f"{label} | before action {index+1} | {'S' if record['success'] else 'F'}",fill="black")
                canvas.paste(image,(x,y+25))
            video.release()
        path = args.output/f"{task}-{seed}.png"
        canvas.save(path)
        files.append(path.name)
    (args.output/"frame-sampling.json").write_text(json.dumps({"passed":True,"files":files,
        "selection":"Four seed-42 B-success C-failure cases; A, B42 and C42 head-camera samples",
        "timing":"Frame index n precedes action n+1; traces record state after each action"},indent=2)+"\n")
    print(json.dumps({"passed":True,"files":files}))


if __name__ == "__main__":
    main()
