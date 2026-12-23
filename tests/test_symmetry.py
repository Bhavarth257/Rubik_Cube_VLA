import mujoco
import numpy as np
import torch

from envs.cube_model import FACES, NORMALS
from envs.hand_cube_env import load_config
from envs.turn_task import RENAMED, SYMMETRIES
from expert.cpu_task import CpuTurnTask


def test_a_rolled_cube_looks_like_a_fresh_one():
    task = CpuTurnTask(load_config())
    task.reset(np.random.default_rng(0), "")
    env, d = task.env, task.env.data
    adr = env.model.joint("cube_free").qposadr[0]
    start = d.qpos[adr + 3:adr + 7].copy()
    task.set_goal(FACES.index("R"), 1)
    fresh = task.observe()
    for i, sym in enumerate(SYMMETRIES.double().numpy()):
        roll, quat = np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(roll, sym.T.flatten())
        mujoco.mju_mulQuat(quat, start, roll)
        d.qpos[adr + 3:adr + 7] = quat
        world = sym.T @ NORMALS.T  # where each face now points, in the frame of the fresh cube
        face = int(np.argmax(NORMALS[FACES.index("R")] @ world))  # the face that now lies where R was
        task.set_goal(face, 1)
        assert task.tilt < 2e-3 and RENAMED[task.symmetry[0], face] == FACES.index("R")
        torch.testing.assert_close(task.observe(), fresh, atol=2e-4, rtol=0)
