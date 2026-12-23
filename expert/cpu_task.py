"""The turning task in CPU MuJoCo, one world: used by the live window and the final scoring."""
import mujoco
import numpy as np
import torch

from envs.cube_model import FACES
from envs.hand_cube_env import HandCubeEnv
from envs.turn_task import MAX_STEPS, TIPS, nearest_symmetry, next_target, observe


class CpuTurnTask:
    def __init__(self, env_cfg):
        self.env = HandCubeEnv(env_cfg)
        m = self.env.model
        self.cube, self.palm = m.body("cube").id, m.body("rh_palm").id
        self.tips = [m.body(t).id for t in TIPS]
        self.neutral = torch.tensor(self.env.action(np.zeros(20)), dtype=torch.float32)[None]

    def reset(self, rng, scramble=None):
        """Same start as in training: fingers partly moved, random colours (the policy never sees them)."""
        self.env.reset(options={"scramble": scramble if scramble is not None else ""})
        self.target = self.neutral.clone()
        self.target[:, 2:] += torch.tensor(0.35 * rng.random() * rng.uniform(-1, 1, 18), dtype=torch.float32)
        self.target.clamp_(-1, 1)
        self.env.data.ctrl[:] = self.env.ctrl(self.target[0].numpy())
        self.start = self.cube_mat()[0]

    def cube_mat(self):
        mujoco.mj_kinematics(self.env.model, self.env.data)
        return torch.tensor(self.env.data.xmat[self.cube].reshape(1, 3, 3), dtype=torch.float32)

    def set_goal(self, face, direction):
        self.goal, self.steps = torch.tensor([[face, direction]]), 0
        self.symmetry, self.tilt = nearest_symmetry(self.cube_mat(), self.start)

    def observe(self):
        env, d = self.env, self.env.data
        mat = self.cube_mat()
        t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)[None]
        k = env.cube.active
        speed = 0.0 if k is None else -d.qvel[env.cube.vadr[k]]
        return observe(t(d.qpos[env.hand_q]), t(d.qvel[env.hand_v]), t(d.xpos[self.cube]),
                       mat, t(d.xpos[self.palm]), t(d.xpos[self.tips]),
                       torch.tensor([-1 if k is None else k]), t(np.radians(env.cube.angle(d))), t(speed),
                       self.goal, self.target, self.symmetry)

    def step(self, action):
        """Returns None while running, else 'success', 'wrong', 'dropped' or 'timeout'."""
        self.target = next_target(self.target, action)
        *_, info = self.env.step(self.target[0].numpy())
        self.steps += 1
        return self.outcome(info["turned"], info["dropped"])

    def outcome(self, turned, dropped):
        face, sign = FACES[int(self.goal[0, 0])], int(self.goal[0, 1])
        if turned:
            return "success" if turned == [(face, sign)] else "wrong"
        if dropped:
            return "dropped"
        return "timeout" if self.steps >= MAX_STEPS else None
