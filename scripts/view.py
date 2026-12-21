"""Live MuJoCo window. Default: the fingers turn a face of a free cube, on repeat.

In the window: left-drag rotates, right-drag pans, scroll zooms, space pauses, Backspace resets.
Double-click the cube, then Ctrl + right-drag to pull on it.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco.viewer
import numpy as np

from envs.cube_model import FACES
from envs.hand_cube_env import HandCubeEnv, load_config

p = argparse.ArgumentParser()
p.add_argument("--demo", choices=["turns", "replay", "still"], default="replay",
               help="replay: a saved finger motion turns a face; turns: joint test, a motor turns every face")
p.add_argument("--file", default="assets/finger_turn.npz")
p.add_argument("--scramble", default="")
p.add_argument("--seconds", type=float, default=0, help="close after this long (0: until the window is closed)")
a = p.parse_args()

if a.demo == "replay":
    saved = np.load(a.file, allow_pickle=True)
    env = HandCubeEnv(cfg=saved["cfg"].item())
else:
    cfg = load_config()
    if a.demo == "turns":
        cfg["cube"].update(weld=True, lift=0.015)
    env = HandCubeEnv(cfg)
paused = [False]


def key(code):
    if code == ord(" "):
        paused[0] = not paused[0]


def reset():
    if a.demo == "replay":
        env.reset(options={"scramble": str(saved["scramble"])})
    else:
        env.reset(options={"scramble": a.scramble})


reset()
m, d, cube = env.model, env.data, env.cube
if a.demo == "turns":
    m.dof_damping[cube.vadr] = 0.03  # slow enough to watch
face, step, rest, t0 = 0, 0, 0, time.time()
with mujoco.viewer.launch_passive(m, d, key_callback=key, show_left_ui=False, show_right_ui=False) as v:
    v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = d.body("cube").xpos, 0.42, 130, -30
    print("window open", flush=True)
    while v.is_running() and not (a.seconds and time.time() - t0 > a.seconds):
        start = time.time()
        if not paused[0]:
            if d.time < 1e-6 and step:  # Backspace in the window
                with v.lock():
                    reset()
                step = 0
            if a.demo == "replay":
                if step > env.substeps * (len(saved["actions"]) + 20):
                    with v.lock():
                        reset()
                    step = 0
            else:
                wave = 0.12 * np.sin(2 * np.pi * 0.4 * d.time + np.arange(m.nu)) if a.demo == "turns" else 0
                ctrl = np.clip(wave, env.ctrl_low, env.ctrl_high)
                ctrl[:2] = 0
            with v.lock():
                for _ in range(8):
                    if a.demo == "replay":  # same control timing as env.step, so the motion repeats exactly
                        ctrl = env.ctrl(saved["actions"][min(step // env.substeps, len(saved["actions"]) - 1)])
                    d.ctrl[:], d.qfrc_applied[:] = ctrl, 0
                    if a.demo == "turns" and d.time > 1.5:
                        if cube.active is None and d.time > rest:
                            cube._split(d, face)
                        elif cube.active is not None:
                            dof = cube.vadr[cube.active]
                            d.qfrc_applied[dof] = -0.07 if cube.angle(d) < 85 else 0
                    mujoco.mj_step(m, d)
                    step += 1
                    if cube.update(d):
                        print("turned", cube.moves[-1], "| solved" if cube.solved else "", flush=True)
                        face, rest = (face + 1) % 6, d.time + 0.5
        v.sync()
        time.sleep(max(0, 8 * m.opt.timestep - (time.time() - start)))
print("window closed", flush=True)
os._exit(0)  # the viewer can crash during normal interpreter shutdown
