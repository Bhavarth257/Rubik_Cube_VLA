"""Live window of a policy in CPU MuJoCo. Reloads the newest checkpoint, so it can run next to training."""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco
import mujoco.viewer
import numpy as np
import torch

from envs.cube_model import FACES, scramble
from envs.turn_task import parse_goals
from expert.cpu_task import CpuTurnTask
from expert.policy import load_policy

p = argparse.ArgumentParser()
p.add_argument("run", help="a run folder in runs/phase2")
p.add_argument("--checkpoint", default="latest.pt")
p.add_argument("--noise", action="store_true", help="also show the exploration noise used in training")
a = p.parse_args()
torch.set_num_threads(1)
path = Path(a.run) / a.checkpoint
while not path.exists():
    time.sleep(1)
net, ck = load_policy(path)
task, rng, loaded = CpuTurnTask(ck["env_cfg"]), np.random.default_rng(0), path.stat().st_mtime
env, goals = task.env, parse_goals(ck["cfg"]["goals"])
m, d, tally = env.model, env.data, []


def fresh():
    task.reset(rng, scramble(6, rng))


def new_goal():
    task.set_goal(*goals[rng.integers(len(goals))].tolist())


fresh()
new_goal()
with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
    v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = d.body("cube").xpos, 0.4, 150, -30
    print("window open", flush=True)
    while v.is_running():
        start = time.time()
        face, sign = task.goal[0].tolist()
        text = (f"Goal: {FACES[face]}{'' if sign == 1 else chr(39)}   (iteration {ck['iteration']})",
                f"last 20 tries: {sum(tally[-20:])}/{len(tally[-20:])} solved")
        v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, *text))
        with v.lock(), torch.no_grad():
            obs = task.observe()
            result = task.step(net.dist(obs).sample() if a.noise else net.act(obs))
        v.sync()
        if result:
            tally.append(result == "success")
            print(f"it {ck['iteration']} goal {FACES[face]}{'' if sign == 1 else chr(39)}: {result}", flush=True)
            if path.stat().st_mtime != loaded:
                loaded = path.stat().st_mtime
                net, ck = load_policy(path)
            if result != "success" or rng.random() < 0.3:
                time.sleep(0.3)
                with v.lock():
                    fresh()
            new_goal()
        time.sleep(max(0, 1 / env.cfg["control_hz"] - (time.time() - start)))
print("window closed", flush=True)
os._exit(0)  # the viewer can crash during normal interpreter shutdown
