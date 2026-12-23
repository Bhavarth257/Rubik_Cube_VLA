"""Gate 2 score: success per move over random (start, move) pairs in CPU MuJoCo, with the deterministic policy."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from envs.cube_model import FACES
from envs.turn_task import parse_goals
from expert.cpu_task import CpuTurnTask
from expert.policy import load_policy


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(float(mid - half), 3), round(float(mid + half), 3)


def init(path):
    global net, task, goals
    torch.set_num_threads(1)
    net, ck = load_policy(path)
    task, goals = CpuTurnTask(ck["env_cfg"]), parse_goals(ck["cfg"]["goals"])


def attempt(seed):
    rng = np.random.default_rng([12345, seed])
    task.reset(rng)
    face, sign = goals[seed % len(goals)].tolist()
    task.set_goal(face, sign)
    result = None
    with torch.no_grad():
        while result is None:
            result = task.step(net.act(task.observe()))
    return FACES[face] + ("" if sign == 1 else "'"), result, task.steps


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    with get_context("spawn").Pool(a.workers, init, (a.checkpoint,)) as pool:
        res = pool.map(attempt, range(a.n), chunksize=5)
    by, steps = defaultdict(Counter), [s for _, r, s in res if r == "success"]
    for move, r, _ in res:
        by[move][r] += 1
    k = sum(c["success"] for c in by.values())
    out = {"checkpoint": a.checkpoint, "n": a.n, "success": k / a.n, "wilson95": wilson(k, a.n),
           "mean_seconds": round(float(np.mean(steps)) / 20, 2) if steps else None,
           "per_move": {m: {"rate": round(c["success"] / c.total(), 3), **c} for m, c in sorted(by.items())}}
    print(json.dumps(out, indent=1, default=int))
    Path(a.checkpoint).with_suffix(".eval.json").write_text(json.dumps(out, indent=1, default=int))
