"""Video of a policy in CPU MuJoCo plus honesty checks. Usage: record.py CHECKPOINT [moves...]"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imageio.v2 as iio
import mujoco
import numpy as np
import torch

from envs.turn_task import parse_goals
from expert.cpu_task import CpuTurnTask
from expert.policy import load_policy

path = Path(sys.argv[1])
net, ck = load_policy(path)
moves = sys.argv[2:] or ck["cfg"]["goals"]
task, rng, frames, sheet = CpuTurnTask(ck["env_cfg"]), np.random.default_rng(3), [], []
m, d, cube = task.env.model, task.env.data, task.env.cube
for name, goal in zip(moves, parse_goals(moves).tolist()):
    task.reset(rng, "")
    task.set_goal(*goal)
    result, clip, touch, overlap, speed, force = None, [], Counter(), 0.0, 0.0, 0.0
    wrench = np.zeros(6)
    while result is None:
        with torch.no_grad():
            result = task.step(net.act(task.observe()))
        for i, (g1, g2) in enumerate(d.contact.geom):
            a, b = m.body(m.geom_bodyid[g1]).name, m.body(m.geom_bodyid[g2]).name
            if "slab" in a + b or a == "cube" or b == "cube":
                overlap = min(overlap, d.contact.dist[i])
                mujoco.mj_contactForce(m, d, i, wrench)
                force = max(force, np.linalg.norm(wrench[:3]))
                if "slab" in a + b:
                    touch[(b if "slab" in a else a).replace("rh_", "")] += 1
        speed = max(speed, np.abs(d.qvel[task.env.hand_v]).max())
        clip.append(np.hstack([task.env.render("side", (360, 360)), task.env.render("top", (360, 360))]))
    print(f"{name:2s} {result:8s} {task.steps / 20:.2f} s | overlap {-1000 * overlap:.1f} mm, peak force {force:.0f} N, "
          f"peak joint speed {speed:.0f} rad/s | turned by {dict(touch.most_common(3))}")
    frames += clip + clip[-1:] * 6
    sheet.append(np.hstack([clip[k][::2, ::2] for k in np.linspace(0, len(clip) - 1, 4).astype(int)]))
iio.mimsave(path.with_name(path.stem + "_video.mp4"), frames, fps=20)
iio.imwrite(path.with_name(path.stem + "_sheet.png"), np.vstack(sheet[:6]))
