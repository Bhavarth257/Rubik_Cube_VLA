"""Rubik's cube: facelet logic, MJCF model, and the rules that connect the two.

Cube frame: x = R, y = U, z = F. Facelets use the kociemba order URFDLB.

Physics: when aligned, the cube is one solid box. When contact torque on a layer about its face axis exceeds the
breakaway torque, the box splits into that layer (on a hinge) and the remaining two layers. When the layer comes to
rest near a quarter turn it snaps, the facelet state is permuted and the cube is one box again. So only one layer can
turn at a time, as on a real cube. Splitting only rewrites model fields that MuJoCo Warp can vary per world.
"""
import ctypes
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path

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


# ---------------------------------------------------------------- rules (cube_rules.cpp)
class _Rules(ctypes.Structure):
    """Same fields, same order as `struct Rules` in cube_rules.cpp."""
    _I, _D = ctypes.c_int, ctypes.c_double
    _fields_ = [("body", _I), ("core", _I), ("slab", _I * 6), ("qadr", _I * 6), ("vadr", _I * 6), ("sticker", _I * 54),
                ("slab_sticker", _I * 21 * 6), ("in_layer", _I * 21 * 6), ("quarter", _I * 54 * 6),
                ("normal", _D * 3 * 6), ("color", _D * 3 * 6), ("parked", _D * 3),
                ("half", _D), ("layer", _D), ("breakaway", _D), ("breakaway_s", _D), ("snap_angle", _D),
                ("snap_speed", _D), ("rejoin_s", _D),
                ("active", _I), ("pushed", _I), ("quiet", _I), ("turned", _I), ("state", ctypes.c_uint8 * 54)]


@lru_cache(maxsize=1)
def _library():
    """Compile cube_rules.cpp if this exact source has not been built for this MuJoCo yet, then load it."""
    src = Path(__file__).with_name("cube_rules.cpp")
    key = hashlib.sha256(src.read_bytes() + mujoco.__version__.encode()).hexdigest()[:12]
    out = src.with_name("build") / f"cube_rules_{key}.so"
    if not out.exists():
        root = Path(mujoco.__file__).parent
        lib = next(root.glob("libmujoco.so.*"))
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}")  # several processes may build at once
        subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-shared", "-fPIC", f"-I{root / 'include'}", str(src),
                        str(lib), f"-Wl,-rpath,{root}", "-o", str(tmp)], check=True)
        os.replace(tmp, out)
    so, ptr = ctypes.CDLL(str(out)), ctypes.c_void_p
    for name, args in {"join": [ptr] * 3, "split": [ptr] * 3 + [ctypes.c_int], "layer_torque": [ptr] * 4,
                       "update": [ptr] * 3, "step": [ptr] * 3 + [ctypes.c_int, ptr]}.items():
        getattr(so, f"rules_{name}").argtypes = args
    assert so.rules_size() == ctypes.sizeof(_Rules), "struct Rules and _Rules differ"
    return so


class Cube:
    """Runs the split/snap rules on one CPU MuJoCo model. Call `step`, or `update` after every mj_step."""

    def __init__(self, model, cfg):
        self.m, self._so = model, _library()
        self.slab = np.array([model.geom(f"slab_{f}").id for f in FACES])
        self.qadr = np.array([model.joint(f"slab_{f}").qposadr[0] for f in FACES])
        self.vadr = np.array([model.joint(f"slab_{f}").dofadr[0] for f in FACES])
        self.sticker = np.array([model.geom(f"sticker_{i}").id for i in range(54)])
        in_layer = [np.flatnonzero(row) for row in IN_LAYER]
        self.slab_sticker = [np.array([model.geom(f"slab_{f}_{i}").id for i in in_layer[k]])
                             for k, f in enumerate(FACES)]
        r = self._r = _Rules(body=model.body("cube").id, core=model.geom("cube_core").id,
                             half=cfg["edge"] / 2, layer=cfg["edge"] / 6, snap_angle=np.radians(cfg["snap_deg"]),
                             **{k: cfg[k] for k in ("breakaway", "breakaway_s", "snap_speed", "rejoin_s")})
        for name, value in {"slab": self.slab, "qadr": self.qadr, "vadr": self.vadr, "sticker": self.sticker,
                            "slab_sticker": self.slab_sticker, "in_layer": in_layer, "quarter": QUARTER,
                            "normal": NORMALS, "color": COLORS, "parked": PARKED}.items():
            np.ctypeslib.as_array(getattr(r, name))[:] = value
        model.geom_sameframe[[r.core, *self.slab]] = 0  # else MuJoCo ignores run-time geom_pos
        self.reset(None)

    def _call(self, name, data, *args):
        return getattr(self._so, f"rules_{name}")(ctypes.byref(self._r), self.m._address,
                                                  None if data is None else data._address, *args)

    def reset(self, data, state=SOLVED):
        np.ctypeslib.as_array(self._r.state)[:] = state
        self.moves = []  # completed (face, signed clockwise quarters)
        self._join(data)

    @property
    def state(self):
        return np.array(self._r.state, np.uint8)

    @property
    def active(self):
        """Index of the turning face, None if aligned."""
        return None if self._r.active < 0 else self._r.active

    @property
    def solved(self):
        return self.active is None and bool((self.state == SOLVED).all())

    def angle(self, data):
        """Clockwise angle in degrees of the turning layer, 0 if aligned."""
        return 0.0 if self.active is None else -np.degrees(data.qpos[self.qadr[self.active]])

    def _join(self, data):
        self._call("join", data)

    def _split(self, data, k):
        self._call("split", data, int(k))

    def layer_torque(self, data):
        """Contact torque on each of the six layers about its own face axis (Nm)."""
        out = np.zeros(6)
        self._call("layer_torque", data, out.ctypes.data)
        return out

    def _finish(self, face):
        if face < 0:
            return None
        self.moves.append((FACES[face], self._r.turned))
        return self.moves[-1]

    def update(self, data):
        """Apply the split and snap rules. Returns (face, clockwise quarters) when a turn completes, else None."""
        return self._finish(self._call("update", data))

    def step(self, data, n):
        """`n` physics steps, each followed by `update`. Returns the turns that completed."""
        turned, face = [], ctypes.c_int()
        while n > 0:
            n -= self._call("step", data, n, ctypes.byref(face))
            if face.value >= 0:
                turned.append(self._finish(face.value))
        return turned
