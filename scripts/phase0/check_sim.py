"""Phase 0: headless EGL rendering of the Shadow Hand, physics speed, kociemba round trip."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import time
from pathlib import Path

import imageio.v3 as iio
import kociemba
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/phase0"
OUT.mkdir(parents=True, exist_ok=True)

m = mujoco.MjModel.from_xml_path(str(ROOT / "third_party/mujoco_menagerie/shadow_hand/scene_right.xml"))
d = mujoco.MjData(m)
print(f"mujoco {mujoco.__version__}  joints={m.njnt} actuators={m.nu} timestep={m.opt.timestep}")

cam = mujoco.MjvCamera()
mujoco.mjv_defaultFreeCamera(m, cam)
with mujoco.Renderer(m, 224, 224) as r:
    mujoco.mj_forward(m, d)
    r.update_scene(d, cam)
    img = r.render()
    n = 300
    t = time.perf_counter()
    for _ in range(n):
        r.update_scene(d, cam)
        r.render()
    dt = time.perf_counter() - t
print(f"render 224x224: {n / dt:.0f} frames/s, image std={img.std():.1f}")
assert img.std() > 5, "rendered image is blank"
iio.imwrite(OUT / "shadow_hand_egl.png", img)

rng = np.random.default_rng(0)
lo, hi = m.actuator_ctrlrange.T
n = 20000
t = time.perf_counter()
for i in range(n):
    if i % 50 == 0:
        d.ctrl[:] = rng.uniform(lo, hi)
    mujoco.mj_step(m, d)
print(f"physics, hand only, 1 CPU thread: {n / (time.perf_counter() - t):.0f} steps/s, finite={np.isfinite(d.qpos).all()}")

# Example from the kociemba README, with its documented solution.
sol = kociemba.solve("DRLUUBFBRBLURRLRUBLRDDFDLFUFUFFDBRDUBRUFLLFDDBFLUBLRBD")
print("kociemba:", sol)
assert sol == "D2 R' D' F2 B D R2 D2 R' F2 D' F2 U' B2 L2 U2 D R2 U"
