import numpy as np
import pytest

from envs.hand_cube_env import HandCubeEnv


@pytest.fixture(scope="module")
def env():
    e = HandCubeEnv()
    yield e
    e.close()


def warnings(d):
    return sum(w.number for w in d.warning)


def test_cube_rests_in_palm(env):
    env.reset(options={"scramble": "R U"})
    p0 = env.data.body("cube").xpos.copy()
    for _ in range(60):
        *_, info = env.step(env.action(np.zeros(20)))
    assert np.linalg.norm(env.data.body("cube").xpos - p0) < 0.01
    assert not info["dropped"] and not env.cube.moves and env.cube.active is None


@pytest.mark.parametrize("seed", range(4))
def test_random_actions_stay_stable(env, seed):
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    a = np.zeros(20)
    for i in range(300):
        if i % 5 == 0:
            a = rng.uniform(-1, 1, 20)
        env.step(a)
        assert np.isfinite(env.data.qpos).all() and warnings(env.data) == 0
        assert (env.data.contact.dist > -0.02).all(), "deep penetration"


def test_floor_ignores_parked_boxes(env):
    """A tumbling cube used to swing its parked collision boxes through the floor."""
    env.reset(options={"scramble": ""})
    env.data.joint("cube_free").qpos[:3] = [0.3, 0, 0.6]
    env.data.joint("cube_free").qvel[3:] = [20, 5, 0]
    for _ in range(40):
        env.step(env.action(np.zeros(20)))
    assert np.abs(env.data.joint("cube_free").qvel[:3]).max() < 10 and warnings(env.data) == 0


def test_fingers_curl_towards_the_cube(env):
    env.reset(options={"scramble": ""})
    tips = [env.data.body(f"rh_{f}distal") for f in ("ff", "mf", "rf", "lf")]
    before = [t.xpos[2] for t in tips]
    ctrl = np.zeros(20)
    ctrl[[8, 11, 14, 18]] = 1.0  # FFJ3, MFJ3, RFJ3, LFJ3
    for _ in range(20):
        env.step(env.action(ctrl))
    assert all(t.xpos[2] > b + 0.03 for t, b in zip(tips, before))


def test_action_round_trip(env):
    ctrl = np.linspace(0.2, 0.8, 20) * (env.ctrl_high - env.ctrl_low) + env.ctrl_low
    ctrl[:2] = 0
    np.testing.assert_allclose(env.ctrl(env.action(ctrl)), ctrl, atol=1e-6)
