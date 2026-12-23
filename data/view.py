"""Live window: watch the recorded solves of a dataset again, from the same scrambles with the same finger motion.

Usage: view.py datasets/NAME [--speed 0.5]      Space pauses. Left-drag rotates, scroll zooms.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["MUJOCO_GL"] = "glfw"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco
import mujoco.viewer
import numpy as np
import torch

from data.record import one_turn
from envs.cube_model import FACES, scramble
from expert.cpu_task import CpuTurnTask
from expert.policy import load_policy
from expert.solve import direction, plan, put_back

p = argparse.ArgumentParser()
p.add_argument("dataset")
p.add_argument("--speed", type=float, default=0.5, help="1 is real time")
a = p.parse_args()
torch.set_num_threads(1)
cfg = json.loads((Path(a.dataset) / "summary.json").read_text())["config"]
seeds = list(dict.fromkeys(json.loads(x)["seed"] for x in open(Path(a.dataset) / "turns.jsonl")))
seeds.sort()
net, ck = load_policy(ROOT / cfg["policy"])
task, paused = CpuTurnTask(ck["env_cfg"]), [False]
m, d, cube = task.env.model, task.env.data, task.env.cube


def key(code):
    if code == ord(" "):
        paused[0] = not paused[0]


with mujoco.viewer.launch_passive(m, d, key_callback=key, show_left_ui=False, show_right_ui=False) as v:
    v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = d.body("cube").xpos, 0.4, 150, -30
    clock = [time.time()]

    def show(title, text):
        while True:
            if not v.is_running():
                print("window closed", flush=True)
                os._exit(0)  # the viewer can crash during normal interpreter shutdown
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, title, text))
            v.sync()
            clock[0] = max(clock[0] + 1 / (20 * a.speed), time.time() - 0.1)
            time.sleep(max(0, clock[0] - time.time()))
            if not paused[0]:
                return

    print("window open", flush=True)
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng([cfg["depth"], seed])  # same random numbers as in record.py
        moves = scramble(cfg["depth"], rng)
        task.reset(rng, moves)
        title = f"Recorded solve {i + 1} of {len(seeds)}   scramble {' '.join(moves)}"
        for _ in range(15):
            show(title, "start")
        for _ in range(12 * cfg["depth"]):
            if cube.solved:
                break
            face, quarters = plan(cube.state)[0]
            sign = direction(task, face, quarters, cfg["avoid"])
            task.set_goal(face, sign)
            name = FACES[face] + ("" if sign == 1 else "'")
            result, _, _ = one_turn(task, net, rng, cfg, lambda pushed: show(
                title, f"turn {name}{'   (fingers pushed off course on purpose)' if pushed else ''}"))
            print(f"solve {i + 1} seed {seed}: {name} {result}", flush=True)
            for _ in range(10):
                show(title, "SOLVED" if cube.solved else f"{name}: {result}, cube put back next")
            if not cube.solved:
                put_back(task, rng)
os._exit(0)
