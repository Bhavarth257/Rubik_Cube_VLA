"""Record expert solves as a LeRobot dataset for the VLA models. ASSISTED task: the cube is put back after every turn.

Usage: record.py configs/record_d1.yaml [--seed 0] [--solves N] [--out datasets/NAME]
Every completed turn becomes one LeRobot episode, because the put-back jumps the scene. Failed turns are not stored.
In some turns the fingers are pushed off course; the stored action is still what the expert wanted, so the models see
how to recover. The cube state is written to turns.jsonl next to the dataset and is never a model input.
"""
import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import yaml

from envs.cube_model import FACES, scramble, solve
from envs.hand_cube_env import CAMERAS
from expert.cpu_task import CpuTurnTask
from expert.policy import load_policy
from expert.solve import direction, plan, put_back

TASK = "solve the cube"


def features(env):
    hand = [env.model.joint(j).name for j in range(env.model.njnt) if env.model.joint(j).name.startswith("rh_")]
    motors = [env.model.actuator(i).name for i in range(env.model.nu)]
    image = {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channels"]}
    return {**{f"observation.images.{c}": image for c in CAMERAS},
            "observation.state": {"dtype": "float32", "shape": (len(hand),), "names": hand},
            "action": {"dtype": "float32", "shape": (len(motors),), "names": motors}}


def one_turn(task, net, rng, cfg, on_step=None):
    """Returns (result, frames, pushed). The expert acts on the true state; the frames hold what a VLA may see.
    With `on_step` (live window) nothing is rendered or stored; the motion is the same."""
    env, frames, result = task.env, [], None
    pushes = rng.random() < cfg["push_share"]
    burst, push = 0, None
    while result is None:
        with torch.no_grad():
            action = net.act(task.observe())
        wanted = (task.target[0, 2:] + 0.25 * action[0]).clamp(-1, 1)
        stored = task.target[0].clone()
        stored[2:] = wanted
        if on_step:
            on_step(pushes)
        else:
            frames.append({**{f"observation.images.{c}": env.render(c).copy() for c in CAMERAS},
                           "observation.state": env.data.qpos[env.hand_q].astype(np.float32),
                           "action": stored.numpy().astype(np.float32), "task": TASK})
        if pushes and burst == 0 and rng.random() < 0.15:
            burst, push = 3, torch.tensor(rng.uniform(-1, 1, 18) * cfg["push_size"], dtype=torch.float32)
        if burst:
            burst -= 1
            action = action + push
        result = task.step(action)
    return result, frames, pushes


def worker(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    index, seeds, cfg, shard = args
    torch.set_num_threads(1)
    net, ck = load_policy(ROOT / cfg["policy"])
    task = CpuTurnTask(ck["env_cfg"])
    data = LeRobotDataset.create(shard.name, fps=20, features=features(task.env), root=shard, robot_type="shadow_hand",
                                 use_videos=False, image_writer_threads=2)
    turns, tally = [], Counter()
    for seed in seeds:
        rng = np.random.default_rng([cfg["depth"], seed])
        task.reset(rng, scramble(cfg["depth"], rng))
        cube = task.env.cube
        for _ in range(12 * cfg["depth"]):  # a solve that needs more tries than this is given up
            if cube.solved:
                break
            before = cube.state
            face, quarters = plan(before)[0]
            sign = direction(task, face, quarters, cfg["avoid"])
            task.set_goal(face, sign)
            result, frames, pushed = one_turn(task, net, rng, cfg)
            tally[result, pushed] += 1
            if result == "success":
                for f in frames:
                    data.add_frame(f)
                data.save_episode()
                turns.append({"seed": seed, "state": "".join(FACES[c] for c in before), "distance": len(solve(before)[0]),
                              "turn": FACES[face] + ("" if sign == 1 else "'"), "frames": len(frames), "pushed": pushed,
                              "solved_after": cube.solved})
            if not cube.solved:
                put_back(task, rng)
        tally["solved" if cube.solved else "given up"] += 1
    data.finalize()
    return turns, tally


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--seed", type=int, default=0, help="first scramble seed")
    p.add_argument("--solves", type=int)
    p.add_argument("--out")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    n, out = a.solves or cfg["solves"], ROOT / (a.out or f"datasets/{cfg['name']}")
    if out.exists():
        sys.exit(f"{out} exists already; delete it or choose another --out")
    shards = out.with_name(out.name + "_shards")
    shutil.rmtree(shards, ignore_errors=True)
    shards.mkdir(parents=True)
    seeds, w, t = range(a.seed, a.seed + n), cfg["workers"], time.time()
    with get_context("spawn").Pool(w) as pool:
        res = pool.map(worker, [(i, seeds[i::w], cfg, shards / f"s{i}") for i in range(w)], chunksize=1)
    from lerobot.datasets.aggregate import aggregate_datasets
    names = [f"s{i}" for i in range(w)]
    aggregate_datasets(names, out.name, roots=[shards / s for s in names], aggr_root=out)
    turns, tally = [x for r in res for x in r[0]], sum((r[1] for r in res), Counter())
    with open(out / "turns.jsonl", "w") as f:  # line number = episode index
        f.writelines(json.dumps(x) + "\n" for x in turns)
    summary = {"config": cfg, "first_seed": a.seed, "solves": tally["solved"], "given_up": tally["given up"],
               "episodes": len(turns), "frames": sum(x["frames"] for x in turns),
               "assisted": "cube put back after every turn", "turns": dict(Counter(x["turn"] for x in turns)),
               "success_calm": tally["success", False] / max(1, sum(v for k, v in tally.items() if k[1:] == (False,))),
               "success_pushed": tally["success", True] / max(1, sum(v for k, v in tally.items() if k[1:] == (True,)))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    shutil.rmtree(shards)
    print(json.dumps(summary, indent=1), f"\n{time.time() - t:.0f} s")
