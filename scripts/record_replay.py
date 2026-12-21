"""Replay a saved finger trajectory: writes a video and checks that the physics stayed honest."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imageio.v2 as iio
import numpy as np
from envs.hand_cube_env import HandCubeEnv

src = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/phase1/finger_turn.npz")
z = np.load(src, allow_pickle=True)
env = HandCubeEnv(z["cfg"].item())
env.reset(options={"scramble": str(z["scramble"])})
frames, worst, motor, touching = [], 0.0, 0.0, set()
for i, a in enumerate(z["actions"]):
    *_, info = env.step(a)
    d, m = env.data, env.model
    names = [(m.body(m.geom_bodyid[x]).name, m.body(m.geom_bodyid[y]).name) for x, y in d.contact.geom]
    for (x, y), dist in zip(names, d.contact.dist):
        if ("cube" in x + y or "slab" in x + y):
            worst = min(worst, dist)
            if env.cube.active is not None and "slab" in x + y:
                touching.add(x if "slab" in y else y)
    motor = max(motor, np.abs(d.qfrc_applied).max())
    if i % 4 == 0 or info["turned"]:
        print(f"t={d.time:.2f}s face={info['active']} angle={info['angle']:.0f} {info['turned'] or ''}")
    frames.append(np.hstack([env.render("side", (480, 480)), env.render("top", (480, 480))]))
print(f"moves {env.cube.moves} | deepest finger/cube overlap {-1e3 * worst:.1f} mm | external motor torque {motor} "
      f"| parts touching the turning face {sorted(touching)} | dropped {env.dropped()}")
iio.mimsave(src.with_suffix(".mp4"), frames, fps=20)
pick = np.linspace(0, len(frames) - 1, 6).astype(int)
iio.imwrite(src.with_suffix(".png"), np.vstack([np.hstack([frames[k][::2, ::2] for k in pick[r:r + 3]]) for r in (0, 3)]))
