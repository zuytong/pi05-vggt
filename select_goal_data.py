"""Select a reproducible episode-level split and download LIBERO demos."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess

from libero.libero import benchmark

DATASET = "https://hf-mirror.com/datasets/physical-intelligence/libero/resolve/20f6ab3"


def download(directory, episode):
    name = "episode_{:06d}.parquet".format(episode)
    target = directory / name
    if target.exists():
        return
    partial = target.with_suffix(".part")
    url = "{}/data/chunk-{:03d}/{}".format(DATASET, episode // 1000, name)
    subprocess.run([
        "curl", "-fsSL", "--retry", "4", "--retry-delay", "2", "--connect-timeout", "10",
        "--max-time", "120", "-o", str(partial), url,
    ], check=True)
    with partial.open("rb") as handle:
        if handle.read(4) != b"PAR1":
            raise ValueError("Invalid parquet header for {}".format(episode))
        handle.seek(-4, 2)
        if handle.read(4) != b"PAR1":
            raise ValueError("Invalid parquet footer for {}".format(episode))
    partial.replace(target)
    print("Downloaded {} ({} bytes)".format(name, target.stat().st_size), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--suite", choices=("libero_goal", "libero_10"), default="libero_goal")
    args = parser.parse_args()
    suite = benchmark.get_benchmark_dict()[args.suite]()
    catalog = [json.loads(line) for line in (args.data / "episodes.jsonl").read_text().splitlines()]
    randomizer = random.Random(42)
    split = {}
    for index in range(suite.n_tasks):
        task = suite.get_task(index).language
        candidates = [row["episode_index"] for row in catalog
                      if row["tasks"] == [task] and row["length"] >= 29]
        selected = randomizer.sample(candidates, 7)
        split[task] = {"train": selected[:5], "val": selected[5:]}
    episodes = sorted(index for task in split.values() for indices in task.values() for index in indices)
    if len(set(episodes)) != 70:
        raise ValueError("Expected 70 distinct LIBERO episodes")
    split_path = args.data / "split.json"
    encoded = json.dumps(split, indent=2)
    if split_path.exists() and split_path.read_text() != encoded:
        raise ValueError("The stored episode split differs from the selected split")
    split_path.write_text(encoded)
    print("Episode split saved", flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda episode: download(args.data, episode), episodes))
    print("Downloaded all 70 {} episodes".format(args.suite), flush=True)


if __name__ == "__main__":
    main()
