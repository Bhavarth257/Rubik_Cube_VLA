"""Physics speed with random finger motion. cpu: full environment with the cube rules. warp: raw GPU physics only."""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from envs.hand_cube_env import HandCubeEnv, build_model, load_config


def cpu_worker(args):
    seed, seconds = args
    env, rng = HandCubeEnv(), np.random.default_rng(seed)
    env.reset(seed=seed)
    n, t = 0, time.time()
    while time.time() - t < seconds:
        if n % 5 == 0:
            a = rng.uniform(-1, 1, 20)
        if env.step(a)[2]:
            env.reset()
        n += 1
    return n / (time.time() - t)


p = argparse.ArgumentParser()
p.add_argument("backend", choices=["cpu", "warp"])
p.add_argument("--n", type=int, nargs="+", default=[1, 6, 12, 16])
p.add_argument("--seconds", type=float, default=6)
a = p.parse_args()
if a.backend == "cpu":
    for n in a.n:
        with Pool(n) as pool:
            r = sum(pool.map(cpu_worker, [(s, a.seconds) for s in range(n)]))
        print(f"cpu {n:3d} processes: {r:8.0f} control steps/s ({r * 25:9.0f} physics steps/s)", flush=True)
else:
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    wp.config.quiet = True
    mjm = build_model(load_config())
    mjm.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)  # Warp has no midphase to disable
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    lo, hi = mjm.actuator_ctrlrange.T
    rng = np.random.default_rng(0)
    for n in a.n:
        try:
            d = mjw.put_data(mjm, mjd, nworld=n, nconmax=80, njmax=300)
            t = time.time()
            mjw.step(m, d)
            wp.synchronize()
            first, steps, t = time.time() - t, 0, time.time()
            while time.time() - t < a.seconds:
                d.ctrl.assign(rng.uniform(lo, hi, (n, mjm.nu)).astype(np.float32))
                for _ in range(125):
                    mjw.step(m, d)
                wp.synchronize()
                steps += 125
            r = steps * n / (time.time() - t)
            free = wp.get_device().free_memory / 1e9
            print(f"warp {n:5d} worlds: {r / 25:8.0f} control steps/s ({r:9.0f} physics steps/s), first step {first:.0f}s, "
                  f"finite {np.isfinite(d.qpos.numpy()).all(1).mean():.1%}, most contacts/world {d.nacon.numpy()[0] / n:.0f}, "
                  f"GPU memory left {free:.1f} GB", flush=True)
        except RuntimeError as e:
            print(f"warp {n} worlds failed: {str(e)[:200]}")
            break
