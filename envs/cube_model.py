"""Rubik's cube: facelet logic, MJCF model, and the rules that connect the two.

Cube frame: x = R, y = U, z = F. Facelets use the kociemba order URFDLB.

Physics: when aligned, the cube is one solid box. When contact torque on a layer about its face axis exceeds the
breakaway torque, the box splits into that layer (on a hinge) and the remaining two layers. When the layer comes to
rest near a quarter turn it snaps, the facelet state is permuted and the cube is one box again. So only one layer can
turn at a time, as on a real cube. Splitting only rewrites model fields that MuJoCo Warp can vary per world.
"""
from functools import lru_cache

import kociemba
import mujoco
import numpy as np

FACES = "URFDLB"
# face: (outward normal, facelet column direction, facelet row direction)
AXES = {"U": ([0, 1, 0], [1, 0, 0], [0, 0, 1]), "R": ([1, 0, 0], [0, 0, -1], [0, -1, 0]),
        "F": ([0, 0, 1], [1, 0, 0], [0, -1, 0]), "D": ([0, -1, 0], [1, 0, 0], [0, 0, -1]),
        "L": ([-1, 0, 0], [0, 0, 1], [0, -1, 0]), "B": ([0, 0, -1], [-1, 0, 0], [0, -1, 0])}
NORMALS = np.array([AXES[f][0] for f in FACES], float)
COLORS = np.array([[1, 1, 1], [0.8, 0.02, 0.02], [0, 0.55, 0.15], [1, 0.85, 0], [1, 0.35, 0], [0, 0.2, 0.8]])
PARKED = np.array([0.0, 0.0, -50.0])  # inactive collision boxes wait here


# ---------------------------------------------------------------- logic
def _stickers():
    out = []
    for n, right, down in AXES.values():
        n, right, down = map(np.array, (n, right, down))
        out += [(tuple(n + c * right + r * down), tuple(n)) for r in (-1, 0, 1) for c in (-1, 0, 1)]
    return out


STICKERS = _stickers()  # 54 of (cubie position, sticker normal)
IN_LAYER = np.array([[np.dot(p, n) == 1 for p, _ in STICKERS] for n in NORMALS])  # [face, facelet], 21 each


def _quarter(n):
    n = np.array(n)
    cross = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    rot = np.outer(n, n) - cross  # -90 degrees about n: clockwise seen from outside
    index = {s: i for i, s in enumerate(STICKERS)}
    perm = np.arange(54)
    for i, (p, m) in enumerate(STICKERS):
        if np.dot(p, n) == 1:
            perm[index[tuple(rot @ p), tuple(rot @ m)]] = i
    return perm


QUARTER = np.array([_quarter(AXES[f][0]) for f in FACES])
SOLVED = np.repeat(np.arange(6, dtype=np.uint8), 9)
MOVES = [f + s for f in FACES for s in ("", "2", "'")]
QUARTER_MOVES = [f + s for f in FACES for s in ("", "'")]


def turn(state, face, quarters):
    """Turn face index `face` clockwise by `quarters`."""
    for _ in range(quarters % 4):
        state = state[QUARTER[face]]
    return state


def apply_moves(state, moves):
    for mv in moves.split() if isinstance(moves, str) else moves:
        state = turn(state, FACES.index(mv[0]), {"": 1, "2": 2, "'": 3}[mv[1:]])
    return state


def invert(moves):
    return [mv[0] + {"": "'", "2": "2", "'": ""}[mv[1:]] for mv in reversed(moves)]


def scramble(depth, rng):
    """`depth` random quarter turns, never undoing the previous one."""
    moves = []
    while len(moves) < depth:
        mv = QUARTER_MOVES[rng.integers(12)]
        if not moves or mv != invert(moves[-1:])[0]:
            moves.append(mv)
    return moves


def _expand(state, depth):
    """All states within `depth` quarter turns of `state`, each with a shortest path."""
    seen = {state.tobytes(): ()}
    frontier = [(state, ())]
    for _ in range(depth):
        nxt = []
        for s, path in frontier:
            for mv in QUARTER_MOVES:
                t = apply_moves(s, [mv])
                if t.tobytes() not in seen:
                    seen[t.tobytes()] = path + (mv,)
                    nxt.append((t, path + (mv,)))
        frontier = nxt
    return seen


@lru_cache(maxsize=1)
def _near_solved():
    return _expand(SOLVED, 3)


def solve(state):
    """(quarter-turn solution, is it shortest?). Exact up to 6 quarter turns, kociemba beyond that."""
    near = _near_solved()
    if state.tobytes() in near:
        return invert(near[state.tobytes()]), True
    best = None
    for key, path in _expand(state, 3).items():
        if key in near and (best is None or len(path) + len(near[key]) < len(best)):
            best = list(path) + invert(near[key])
    if best is not None:
        return best, True
    sol = kociemba.solve("".join(FACES[c] for c in state)).split()
    return [q for mv in sol for q in ([mv[0]] * 2 if mv.endswith("2") else [mv])], False


# ---------------------------------------------------------------- model
def add_cube(spec, cfg, pos, quat=(1, 0, 0, 0)):
    """Add the cube to an MjSpec. Mass: 20% core, 80% shared by the six layers."""
    h, layer = cfg["edge"] / 2, cfg["edge"] / 6
    box, black = mujoco.mjtGeom.mjGEOM_BOX, [0.03, 0.03, 0.03, 1]

    def inertial(body, mass, half, at=(0, 0, 0)):
        body.explicitinertial = True
        body.mass, body.ipos = mass, at
        half = np.asarray(half)
        body.inertia = mass / 3 * np.array([half[1]**2 + half[2]**2, half[0]**2 + half[2]**2, half[0]**2 + half[1]**2])

    def stickers(body, prefix, which, alpha):
        for i in which:
            p, n = map(np.array, STICKERS[i])
            center = 2 * layer * p + (h - 2 * layer + 0.0002) * n  # sticker plane sits on the cube surface
            body.add_geom(name=f"{prefix}{i}", type=box, pos=center, size=np.where(n != 0, 0.0002, 0.86 * layer),
                          contype=0, conaffinity=0, group=2, mass=0, rgba=[*COLORS[i // 9], alpha])

    def collider(body, name, at, size, alpha, conaffinity):
        body.add_geom(name=name, conaffinity=conaffinity, type=box, pos=at, size=size, rgba=[*black[:3], alpha], group=2, mass=0, condim=4,
                      friction=[cfg["pad_friction"], 0.005, 0.0001], solref=[0.005, 1], solimp=[0.9, 0.99, 0.001, 0.5, 2],
                      priority=1)

    core = spec.worldbody.add_body(name="cube", pos=pos, quat=quat)
    if not cfg["weld"]:
        core.add_freejoint(name="cube_free")
    inertial(core, 0.2 * cfg["mass"], [h] * 3)
    collider(core, "cube_core", [0, 0, 0], [h] * 3, 1, 1)
    stickers(core, "sticker_", range(54), 1)
    for k, face in enumerate(FACES):
        n = NORMALS[k]
        slab = core.add_body(name=f"slab_{face}")
        half = np.where(n != 0, layer, h)
        inertial(slab, 0.8 * cfg["mass"] / 6, half, 2 * layer * n)
        slab.add_joint(name=f"slab_{face}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=n,
                       stiffness=cfg["detent_stiffness"], damping=cfg["damping"], frictionloss=cfg["friction_torque"])
        collider(slab, f"slab_{face}", PARKED, half, 0, 0)  # conaffinity 0: parked boxes pass through the floor
        stickers(slab, f"slab_{face}_", np.flatnonzero(IN_LAYER[k]), 0)
    parts = ["cube"] + [f"slab_{f}" for f in FACES]
    for i, b1 in enumerate(parts):  # the cube never collides with itself
        for b2 in parts[i + 1:]:
            spec.add_exclude(bodyname1=b1, bodyname2=b2)
    # Collision boxes move at run time, so MuJoCo's precomputed per-body bounding volumes must not be used.
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE


class Cube:
    """Runs the split/snap rules on one CPU MuJoCo model. Call `update` after every mj_step."""

    def __init__(self, model, cfg):
        self.m, self.cfg = model, cfg
        self.h, self.layer = cfg["edge"] / 2, cfg["edge"] / 6
        self.body = model.body("cube").id
        self.core = model.geom("cube_core").id
        self.slab = np.array([model.geom(f"slab_{f}").id for f in FACES])
        self.qadr = np.array([model.joint(f"slab_{f}").qposadr[0] for f in FACES])
        self.vadr = np.array([model.joint(f"slab_{f}").dofadr[0] for f in FACES])
        self.sticker = np.array([model.geom(f"sticker_{i}").id for i in range(54)])
        self.slab_sticker = [np.array([model.geom(f"slab_{f}_{i}").id for i in np.flatnonzero(IN_LAYER[k])])
                             for k, f in enumerate(FACES)]
        model.geom_sameframe[[self.core, *self.slab]] = 0  # else MuJoCo ignores run-time geom_pos
        self._wrench = np.zeros(6)
        self.reset(None)

    def reset(self, data, state=SOLVED):
        self.state = np.array(state, np.uint8)
        self.active = None
        self.moves = []  # completed (face, signed clockwise quarters)
        self._join(data)

    @property
    def solved(self):
        return self.active is None and bool((self.state == SOLVED).all())

    def angle(self, data):
        """Clockwise angle in degrees of the turning layer, 0 if aligned."""
        return 0.0 if self.active is None else -np.degrees(data.qpos[self.qadr[self.active]])

    def _join(self, data):
        m = self.m
        m.geom_pos[self.core], m.geom_size[self.core] = 0, self.h
        m.geom_pos[self.slab] = PARKED
        m.geom_rgba[self.slab, 3] = 0
        m.geom_rgba[np.concatenate(self.slab_sticker), 3] = 0
        m.geom_rgba[self.sticker, :3], m.geom_rgba[self.sticker, 3] = COLORS[self.state], 1
        m.qpos_spring[self.qadr] = 0
        self.active, self.pushed = None, 0
        if data is not None:
            data.qpos[self.qadr] = 0
            data.qvel[self.vadr] = 0

    def _split(self, data, k):
        m, n = self.m, NORMALS[k]
        self._join(data)
        self.active, self.quiet = k, 0
        m.geom_pos[self.core] = -self.layer * n
        m.geom_size[self.core] = np.where(n != 0, 2 * self.layer, self.h)
        m.geom_pos[self.slab[k]] = 2 * self.layer * n
        m.geom_rgba[self.slab[k], 3] = 1
        m.geom_rgba[self.sticker[IN_LAYER[k]], 3] = 0
        m.geom_rgba[self.slab_sticker[k], :3] = COLORS[self.state[IN_LAYER[k]]]
        m.geom_rgba[self.slab_sticker[k], 3] = 1

    def layer_torque(self, data):
        """Contact torque on each of the six layers about its own face axis (Nm)."""
        out = np.zeros(6)
        if data.ncon == 0:
            return out
        con = data.contact
        pairs, moving = con.geom, -1 if self.active is None else self.slab[self.active]
        first, second = pairs[:, 0], pairs[:, 1]
        idx = np.flatnonzero((first == self.core) | (second == self.core) | (first == moving) | (second == moving))
        if idx.size == 0:
            return out
        force = np.zeros((idx.size, 3))
        for row, c in enumerate(idx):
            mujoco.mj_contactForce(self.m, data, c, self._wrench)  # zero for inactive contacts
            force[row] = self._wrench[:3]
        on_second = (second[idx] == self.core) | (second[idx] == moving)
        rot = data.xmat[self.body].reshape(3, 3)
        force = np.einsum("cij,ci->cj", con.frame[idx].reshape(-1, 3, 3), force) @ rot
        force[~on_second] *= -1
        arm = (con.pos[idx] - data.xpos[self.body]) @ rot
        a, f = arm.T, force.T
        torque = np.stack([a[1] * f[2] - a[2] * f[1], a[2] * f[0] - a[0] * f[2], a[0] * f[1] - a[1] * f[0]], 1)
        if self.active is None:
            return ((arm @ NORMALS.T > self.layer) * (torque @ NORMALS.T)).sum(0)
        out[self.active] = (torque[np.where(on_second, second[idx], first[idx]) == moving] @ NORMALS[self.active]).sum()
        return out

    def update(self, data):
        """Apply the split and snap rules. Returns (face, clockwise quarters) when a turn completes, else None."""
        if self.active is None:
            torque = np.abs(self.layer_torque(data))
            self.pushed = self.pushed + 1 if torque.max() > self.cfg["breakaway"] else 0
            if self.pushed * self.m.opt.timestep >= self.cfg["breakaway_s"]:  # a tap is not enough
                self._split(data, int(torque.argmax()))
            return None
        k = self.active
        q, v = data.qpos[self.qadr[k]], data.qvel[self.vadr[k]]
        quarters = round(q / (np.pi / 2))
        self.m.qpos_spring[self.qadr[k]] = quarters * np.pi / 2
        if abs(q - quarters * np.pi / 2) > np.radians(self.cfg["snap_deg"]) or abs(v) > self.cfg["snap_speed"]:
            self.quiet = 0
            return None
        if quarters == 0:  # not turned: rejoin only once the push has been over for a while
            pushed = abs(self.layer_torque(data)[k]) > 0.1 * self.cfg["breakaway"]
            self.quiet = 0 if pushed else self.quiet + 1
            if self.quiet * self.m.opt.timestep > self.cfg["rejoin_s"]:
                self._join(data)
            return None
        self.state = turn(self.state, k, -quarters)
        self._join(data)
        self.moves.append((FACES[k], -quarters))
        return self.moves[-1]
