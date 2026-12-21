"""Search for an open-loop finger motion that turns a face of the free cube (cross-entropy method, CPU).

A motion is 3 key poses of the 18 finger/thumb actuators, joined linearly. Open-loop: nothing reacts to the cube.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from envs.hand_cube_env import HandCubeEnv, load_config

KEYS, STEPS, HOLD = 3, 36, 8  # control steps at 20 Hz
_env = None


def init(cfg):
    global _env
    _env = HandCubeEnv(cfg)


def expand(x):
    """Key poses -> action sequence, starting from the open hand."""
    start = _env.action(np.zeros(20))
    keys = np.vstack([start, np.hstack([np.zeros((KEYS, 2)), x.reshape(KEYS, 18)])])
    t = np.linspace(0, KEYS, STEPS)
    acts = np.array([np.interp(t, np.arange(KEYS + 1), keys[:, j]) for j in range(20)]).T
    return np.clip(np.vstack([acts, np.repeat(acts[-1:], HOLD, 0)]), -1, 1)


def score(x):
    env = _env
    env.reset(options={"scramble": ""})
    p0, best, near = env.data.body("cube").xpos.copy(), 0.0, 0.0
    for a in expand(x):
        *_, done, _, info = env.step(a)
        if info["dropped"]:
            return best / 90 - 2, 0
        best = max(best, abs(info["angle"]))
        near = max(near, np.abs(env.cube.layer_torque(env.data)).max() / env.cfg["cube"]["breakaway"])
    moved = np.linalg.norm(env.data.body("cube").xpos - p0)
    turns = len(env.cube.moves)
    return (3 if turns == 1 else 1.5 if turns else best / 90) + 0.2 * min(near, 1) - 5 * max(0, moved - 0.02), turns


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--weld", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", default="runs/phase1/finger_turn.npz")
    a = p.parse_args()
    cfg = load_config()
    if a.weld:
        cfg["cube"].update(weld=True, lift=0.015)
    init(cfg)
    rng = np.random.default_rng(a.seed)
    mean, std = np.tile(_env.action(np.zeros(20))[2:], KEYS), np.full(18 * KEYS, 0.7)
    best, best_x, t0, gen = -9, None, time.time(), 0
    with Pool(a.workers, init, (cfg,)) as pool:
        while time.time() - t0 < a.seconds:
            xs = np.clip(mean + std * rng.standard_normal((600, 18 * KEYS)), -1, 1)
            res = pool.map(score, xs, chunksize=10)
            r = np.array([s for s, _ in res])
            top = np.argsort(-r)[:30]
            mean, std = 0.3 * mean + 0.7 * xs[top].mean(0), 0.3 * std + 0.7 * xs[top].std(0) + 0.03
            if r[top[0]] > best:
                best, best_x = r[top[0]], xs[top[0]]
            gen += 1
            if gen % 5 == 1:
                print(f"gen {gen} {time.time() - t0:.0f}s best {best:.2f} top30 {r[top].mean():.2f} "
                      f"turned in {np.mean([t > 0 for _, t in res]):.0%}", flush=True)
    s, turns = score(best_x)
    print(f"best score {s:.2f}, moves {_env.cube.moves}, cube at {_env.data.body('cube').xpos.round(3)}")
    np.savez(a.out, actions=expand(best_x), cfg=np.array(cfg, dtype=object), scramble="")
