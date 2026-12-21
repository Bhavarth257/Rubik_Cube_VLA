"""Shadow Hand + Rubik's cube: MuJoCo scene and Gymnasium environment (CPU)."""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import yaml

from envs.cube_model import FACES, SOLVED, Cube, add_cube, apply_moves, scramble

ROOT = Path(__file__).resolve().parents[1]
HAND = ROOT / "third_party/mujoco_menagerie/shadow_hand/right_hand.xml"
CAMERAS = ("top", "side")
PALM = np.array([0.317, -0.002, 0.0])  # a point under the cube, in the hand frame


def load_config(path=ROOT / "configs/env.yaml"):
    return yaml.safe_load(open(path))


def look_at(eye, target, up=(0, 0, 1)):
    """xyaxes for a camera at `eye` looking at `target`."""
    z = np.subtract(eye, target).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return [*x, *np.cross(z, x)]


def build_model(cfg, visuals=True):
    spec = mujoco.MjSpec.from_file(str(HAND))
    spec.option.timestep = cfg["timestep"]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.headlight.ambient = [0.45] * 3
    spec.visual.headlight.diffuse = [0.45] * 3
    spec.visual.headlight.specular = [0.05] * 3
    spec.stat.extent, spec.stat.center = 0.4, [0.3, 0, cfg["hand"]["height"]]  # parked boxes would inflate this
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960

    forearm, height = spec.body("rh_forearm"), cfg["hand"]["height"]
    forearm.pos = [0, 0, height]
    tilt = np.radians(cfg["hand"]["tilt_deg"])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, np.array([np.cos(tilt / 2), 0, -np.sin(tilt / 2), 0]), np.array([0, 0.5**0.5, 0, 0.5**0.5]))  # menagerie pose: palm up
    forearm.quat = quat

    world = spec.worldbody
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1], rgba=[0.45, 0.48, 0.52, 1],
                   conaffinity=0)
    world.add_light(pos=[0.3, 0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                    diffuse=[0.35] * 3, castshadow=True)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.array([np.cos(tilt / 2), 0, -np.sin(tilt / 2), 0]))
    center = rot.reshape(3, 3) @ (PALM + [0, 0, 0.019 + cfg["cube"]["edge"] / 2 + cfg["cube"]["lift"]]) + [0, 0, height]
    # Cube U face up, F face towards the fingertips.
    add_cube(spec, cfg["cube"], center, quat=[0.5, 0.5, 0.5, 0.5])
    world.add_camera(name="top", pos=center + [0.0, 0, 0.27], xyaxes=look_at(center + [0.0, 0, 0.27], center, (1, 0, 0)),
                     fovy=38)
    eye = center + np.array([0.16, -0.19, 0.15])
    world.add_camera(name="side", pos=eye, xyaxes=look_at(eye, center), fovy=38)
    if not visuals:  # GPU training: drop every shape that cannot collide
        for g in list(spec.geoms):
            if g.classname.name.endswith("visual") or (g.contype == 0 and g.conaffinity == 0):
                spec.delete(g)
    return spec.compile()


class HandCubeEnv(gym.Env):
    """Actions: 20 (or 18, wrist fixed) position targets in [-1, 1]. Faces turn by the rules in cube_model."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, cfg=None, images=False, depth=1):
        self.cfg = cfg or load_config()
        self.model = build_model(self.cfg)
        self.data = mujoco.MjData(self.model)
        self.cube = Cube(self.model, self.cfg["cube"])
        self.depth, self.images, self._renderer = depth, images, None
        m = self.model
        self.substeps = round(1 / self.cfg["control_hz"] / m.opt.timestep)
        hand = [j for j in range(m.njnt) if m.joint(j).name.startswith("rh_")]
        self.hand_q, self.hand_v = m.jnt_qposadr[hand], m.jnt_dofadr[hand]
        self.ctrl_low, self.ctrl_high = m.actuator_ctrlrange.T
        self.action_space = gym.spaces.Box(-1, 1, (m.nu,), np.float32)
        spaces = {"state": gym.spaces.Box(-np.inf, np.inf, (len(hand),), np.float32)}
        if images:
            spaces |= {c: gym.spaces.Box(0, 255, (224, 224, 3), np.uint8) for c in CAMERAS}
        self.observation_space = gym.spaces.Dict(spaces)

    def ctrl(self, action):
        ctrl = self.ctrl_low + (np.clip(action, -1, 1) + 1) / 2 * (self.ctrl_high - self.ctrl_low)
        if not self.cfg["hand"]["use_wrist"]:
            ctrl[:2] = 0  # rh_A_WRJ2, rh_A_WRJ1
        return ctrl

    def action(self, ctrl):
        """Inverse of `ctrl`: normalised action for actuator targets in radians."""
        return 2 * (np.asarray(ctrl) - self.ctrl_low) / (self.ctrl_high - self.ctrl_low) - 1

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        moves = (options or {}).get("scramble")
        if moves is None:
            moves = scramble(self.depth, self.np_random)
        self.cube.reset(self.data, apply_moves(SOLVED, moves))
        self.data.ctrl[:] = self.ctrl(self.action(np.zeros(self.model.nu)))
        mujoco.mj_forward(self.model, self.data)
        return self.observe(), {"scramble": moves}

    def dropped(self):
        if self.cfg["cube"]["weld"]:
            return False
        palm = self.data.body("rh_palm").xpos
        return bool(self.data.body("cube").xpos[2] < palm[2] - 0.03)

    def step(self, action):
        self.data.ctrl[:] = self.ctrl(action)
        turned = []
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            move = self.cube.update(self.data)
            if move:
                turned.append(move)
        solved, dropped = self.cube.solved, self.dropped()
        info = {"turned": turned, "angle": self.cube.angle(self.data), "solved": solved, "dropped": dropped,
                "active": None if self.cube.active is None else FACES[self.cube.active]}
        return self.observe(), float(solved), solved or dropped, False, info

    def observe(self):
        obs = {"state": self.data.qpos[self.hand_q].astype(np.float32)}
        if self.images:
            obs |= {c: self.render(c) for c in CAMERAS}
        return obs

    def render(self, camera="side", size=(224, 224)):
        if self._renderer is None or (self._renderer.height, self._renderer.width) != size:
            if self._renderer:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, *size)
        self._renderer.update_scene(self.data, camera)
        return self._renderer.render()

    def close(self):
        if self._renderer:
            self._renderer.close()
            self._renderer = None
