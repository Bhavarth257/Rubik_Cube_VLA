import mujoco
import numpy as np
import pytest
import yaml

from envs.cube_model import (FACES, IN_LAYER, MOVES, NORMALS, SOLVED, Cube, add_cube, apply_moves, invert, scramble,
                             solve)

CFG = yaml.safe_load(open("configs/env.yaml"))["cube"]


def make(**over):
    cfg = CFG | over
    spec = mujoco.MjSpec()
    spec.option.gravity = [0, 0, 0]
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    add_cube(spec, cfg, [0, 0, 0])
    m = spec.compile()
    return m, mujoco.MjData(m), Cube(m, cfg)


# ---- logic
@pytest.mark.parametrize("mv", MOVES)
def test_move_then_inverse(mv):
    s = apply_moves(SOLVED, [mv])
    assert not (s == SOLVED).all()
    assert (apply_moves(s, invert([mv])) == SOLVED).all()


def test_sexy_move_has_order_six():
    s = SOLVED
    for i in range(1, 7):
        s = apply_moves(s, "R U R' U'")
        assert (s == SOLVED).all() == (i == 6)


def test_deep_scrambles_are_solved():
    rng = np.random.default_rng(0)
    for _ in range(25):
        s = apply_moves(SOLVED, scramble(20, rng))
        assert (apply_moves(s, solve(s)[0]) == SOLVED).all()


def test_shallow_solutions_are_never_longer_than_the_scramble():
    rng = np.random.default_rng(1)
    for depth in range(1, 7):
        for _ in range(4):
            s = apply_moves(SOLVED, scramble(depth, rng))
            sol, exact = solve(s)
            assert exact and len(sol) <= depth and (apply_moves(s, sol) == SOLVED).all()


# ---- physics
def test_mass_and_layers():
    m, _, _ = make()
    assert m.body_mass.sum() == pytest.approx(CFG["mass"])
    assert (IN_LAYER.sum(1) == 21).all()


@pytest.mark.parametrize("face", range(6))
@pytest.mark.parametrize("sign", [1, -1])
def test_physical_turn_matches_logic(face, sign):
    """Drive one layer with a torque: the facelets must change by exactly that quarter turn."""
    m, d, cube = make(weld=True)
    cube._split(d, face)
    for _ in range(3000):
        q = d.qpos[cube.qadr[face]]
        d.qfrc_applied[cube.vadr[face]] = -sign * 0.045 if abs(q) < np.radians(60) else 0
        mujoco.mj_step(m, d)
        if cube.update(d):
            break
    assert cube.moves == [(FACES[face], sign)]
    assert (cube.state == apply_moves(SOLVED, [FACES[face] + ("" if sign == 1 else "'")])).all()


@pytest.mark.parametrize("face", range(6))
def test_moving_stickers_line_up_with_the_result(face):
    """Just before the snap, the turned stickers must sit where the permuted state then draws the same colours."""
    m, d, cube = make(weld=True)
    cube.reset(d, apply_moves(SOLVED, "R U F' L D' B R'"))
    cube._split(d, face)
    d.qpos[cube.qadr[face]] = -np.pi / 2
    mujoco.mj_forward(m, d)
    moved = {tuple(np.round(d.geom_xpos[g], 4) + 0.0): m.geom_rgba[g, :3].copy() for g in cube.slab_sticker[face]}
    assert cube.update(d) == (FACES[face], 1)
    fixed = {tuple(np.round(d.geom_xpos[g], 4) + 0.0): m.geom_rgba[g, :3] for g in cube.sticker[IN_LAYER[face]]}
    assert moved.keys() == fixed.keys()
    for p in moved:
        np.testing.assert_allclose(moved[p], fixed[p])


def finger(force, seconds=0.6):
    """Push the front face's top-right corner sideways (+x) with a small ball on a slider; the cube is welded."""
    spec = mujoco.MjSpec()
    spec.option.gravity = [0, 0, 0]
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    cfg = CFG | {"weld": True}
    add_cube(spec, cfg, [0, 0, 0])
    ball = spec.worldbody.add_body(name="ball", pos=[-0.0375, 0.019, 0.02])
    ball.add_joint(name="ball", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=2)
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008, 0, 0], mass=0.05)
    m = spec.compile()
    d, cube = mujoco.MjData(m), Cube(m, cfg)
    peak = 0
    for _ in range(int(seconds / 0.002)):
        d.qfrc_applied[m.joint("ball").dofadr[0]] = force
        mujoco.mj_step(m, d)
        cube.update(d)
        peak = max(peak, abs(cube.angle(d)))
    return cube, peak


def test_light_push_does_not_turn_a_face():
    cube, peak = finger(0.8)  # 0.8 N at a 20 mm lever = 0.016 Nm, below breakaway
    assert cube.active is None and not cube.moves and peak < 1


def test_firm_push_turns_the_top_face():
    cube, peak = finger(4.0)
    assert peak > 20 or cube.moves
    assert {f for f, _ in cube.moves} <= {"U"} and (cube.active in (None, FACES.index("U")))
