"""Solve whole scrambles: a solver picks the turns, the trained hand carries them out, in CPU MuJoCo without resets.

Usage: solve.py CHECKPOINT [--depths 1 3 5 10 20] [--n 100] [--avoid R L "U'"]      success rate per scramble depth
       solve.py CHECKPOINT --view [--depths 20]                                     live window, one scramble after another
This uses the exact cube state, so it is the expert's result, not a VLA result.
"""
import argparse
import os
import sys
import time
from collections import Counter
from itertools import groupby
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from envs.cube_model import FACES, scramble, solve
from envs.turn_task import ACTION_SCALE
from expert.cpu_task import CpuTurnTask
from expert.eval_expert import wilson
from expert.policy import load_policy

OPEN_STEPS = 12  # control steps to open the hand between turns (0.6 s)
STEPS_PER_MOVE = 600  # time limit from PLAN.md section 6: control steps per scramble move


def plan(state, avoid):
    """Quarter turns (face, direction) to the solved state. A direction in `avoid` becomes opposite turns (R = R' R' R')."""
    out = []
    for face, group in groupby(solve(state)[0], key=lambda mv: mv[0]):
        turns = sum(-1 if mv.endswith("'") else 1 for mv in group) % 4
        cw, ccw = turns + 10 * (face in avoid), (4 - turns) % 4 + 10 * (face + "'" in avoid)
        out += [(FACES.index(face), 1)] * turns if turns and cw <= ccw else [(FACES.index(face), -1)] * ((4 - turns) % 4)
    return out


def open_hand(task, on_step, steps=OPEN_STEPS):
    """Move the fingers back to the open start pose. Returns (turns that happened by accident, dropped)."""
    turned, dropped = [], False
    for _ in range(steps):
        on_step("opening the hand")
        task.target = task.target + (task.neutral - task.target).clamp(-ACTION_SCALE, ACTION_SCALE)
        *_, info = task.env.step(task.target[0].numpy())
        turned, dropped = turned + info["turned"], dropped or info["dropped"]
    return turned, dropped


def episode(task, net, depth, rng, avoid, on_step=lambda text: None, reopen=True):
    """Returns (outcome, control steps, results of the single turns)."""
    task.reset(rng, scramble(depth, rng))
    cube, tally, steps, todo = task.env.cube, Counter(), 0, []
    while not cube.solved:
        if not todo:
            todo = plan(cube.state, avoid)
            if not todo:  # already solved, only a layer is still loose
                todo = [(cube.active, 1)]
        face, sign = todo[0]
        task.set_goal(face, sign)
        result = None
        while result is None:
            if steps >= STEPS_PER_MOVE * depth:
                return "out of time", steps, tally
            on_step(f"{FACES[face]}{'' if sign == 1 else chr(39)}   {len(todo)} turns left")
            with torch.no_grad():
                result = task.step(net.act(task.observe()))
            steps += 1
        tally[result] += 1
        if result == "dropped":
            return "dropped", steps, tally
        todo = todo[1:] if result == "success" else []  # anything unexpected: plan again from the real state
        if reopen and not cube.solved:
            turned, dropped = open_hand(task, on_step)
            steps += OPEN_STEPS
            if dropped:
                return "dropped", steps, tally
            if turned:
                tally["turned while opening"] += len(turned)
                todo = []
    return "solved", steps, tally


def init(path):
    global net, task
    torch.set_num_threads(1)
    net, ck = load_policy(path)
    task = CpuTurnTask(ck["env_cfg"])


def job(args):
    depth, seed, avoid = args
    return depth, *episode(task, net, depth, np.random.default_rng([777, depth, seed]), avoid)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--depths", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--avoid", nargs="*", default=[], help="turns the hand cannot do well")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--view", action="store_true")
    a = p.parse_args()
    if a.view:
        import mujoco
        import mujoco.viewer
        init(a.checkpoint)
        m, d, rng, done = task.env.model, task.env.data, np.random.default_rng(), Counter()
        with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
            v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = d.body("cube").xpos, 0.4, 150, -30
            clock = [time.time()]

            def show(text):
                if not v.is_running():
                    os._exit(0)
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, text,
                             "  ".join(f"{k}: {n}" for k, n in done.items())))
                v.sync()
                clock[0] = max(clock[0] + 1 / task.env.cfg["control_hz"], time.time() - 0.1)
                time.sleep(max(0, clock[0] - time.time()))

            while v.is_running():
                outcome, steps, tally = episode(task, net, a.depths[-1], rng, a.avoid, show)
                done[outcome] += 1
                print(f"{outcome} after {steps / 20:.0f} s, turns {dict(tally)}", flush=True)
                for _ in range(40):
                    show(outcome.upper())
        os._exit(0)  # the viewer can crash during normal interpreter shutdown
    print("depth | solved (95% interval) | median time to solve | turns tried per solve | how the rest ended | single turns")
    with get_context("spawn").Pool(a.workers, init, (a.checkpoint,)) as pool:
        for depth in a.depths:
            r = pool.map(job, [(depth, s, a.avoid) for s in range(a.n)], chunksize=1)
            ok = [x for x in r if x[1] == "solved"]
            rest = Counter(x[1] for x in r if x[1] != "solved")
            turns = sum((x[3] for x in r), Counter())
            print(f"{depth:5d} | {len(ok) / len(r):.0%} {wilson(len(ok), len(r))} | "
                  f"{np.median([x[2] for x in ok]) / 20 if ok else 0:.1f} s | "
                  f"{np.mean([x[3].total() for x in ok]) if ok else 0:.1f} | {dict(rest)} | {dict(turns)}", flush=True)
