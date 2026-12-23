"""Checks a recorded dataset: labels line up, stored actions turn the cube when replayed. Writes a picture sheet.

Usage: check.py datasets/NAME [--replays 40]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import imageio.v2 as iio
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from envs.cube_model import FACES, apply_moves, scramble, SOLVED
from expert.cpu_task import CpuTurnTask
from expert.policy import load_policy

p = argparse.ArgumentParser()
p.add_argument("dataset")
p.add_argument("--replays", type=int, default=40)
a = p.parse_args()
root = Path(a.dataset)
data, summary = LeRobotDataset(root.name, root=root), json.loads((root / "summary.json").read_text())
turns = [json.loads(x) for x in open(root / "turns.jsonl")]
start, end = np.array(data.meta.episodes["dataset_from_index"]), np.array(data.meta.episodes["dataset_to_index"])
assert len(turns) == data.num_episodes and (end - start == [t["frames"] for t in turns]).all(), "labels do not line up"
print(f"{data.num_episodes} episodes, {data.num_frames} frames, {data.fps} fps; labels line up")
table = data.hf_dataset.with_format("numpy", columns=["observation.state", "action"])
_, ck = load_policy(ROOT / summary["config"]["policy"])
task, ok, off, n = CpuTurnTask(ck["env_cfg"]), 0, 0.0, 0
first = [i for i, t in enumerate(turns) if not t["pushed"] and (i == 0 or turns[i - 1]["seed"] != t["seed"])]
for i in first[:a.replays]:  # first turns without pushes can be repeated exactly from the seed
    t = turns[i]
    rng = np.random.default_rng([summary["config"]["depth"], t["seed"]])
    moves = scramble(summary["config"]["depth"], rng)
    if "".join(FACES[c] for c in apply_moves(SOLVED, moves)) != t["state"]:
        continue  # an earlier try of this scramble failed
    task.reset(rng, moves)
    rows, done = table[int(start[i]):int(end[i])], []
    for state, action in zip(rows["observation.state"], rows["action"]):
        off = max(off, np.abs(state - task.env.data.qpos[task.env.hand_q]).max())
        done += task.env.step(action)[-1]["turned"]
    n, ok = n + 1, ok + (done == [(t["turn"][0], -1 if t["turn"].endswith("'") else 1)])
print(f"replayed stored actions: {ok} of {n} turned the right face; joint angles differ by at most {off:.4f} rad")
rows = []
for i in np.linspace(0, len(turns) - 1, 4).astype(int):
    pick = np.linspace(start[i], end[i] - 1, 4).astype(int)
    f = [data[int(k)] for k in pick]
    rows.append(np.hstack([np.hstack([(x[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                                      for c in ("side", "top")]) for x in f[::3]]))
    print(f"row {len(rows)}: turn {turns[i]['turn']}, pushed {turns[i]['pushed']}")
iio.imwrite(root / "sheet.png", np.vstack(rows))
