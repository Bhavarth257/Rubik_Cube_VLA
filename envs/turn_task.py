"""The expert's task: turn one given face by a quarter. Shared by the GPU trainer and the CPU evaluator/viewer.

Goal: (face index, direction) with direction +1 clockwise, -1 counter-clockwise.
Action: 18 changes of the finger/thumb targets, so the recorded VLA action stays the absolute 20-dim target.
"""
import torch
import torch.nn.functional as F

from envs.cube_model import FACES, QUARTER_MOVES

TIPS = ["rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal", "rh_thdistal"]
N_ACT, N_OBS = 18, 107
ACTION_SCALE = 0.25  # largest change of a normalised target per control step
MAX_STEPS = 80  # per quarter turn (4 s)


def parse_goals(names):
    """["F", "F'"] or ["all"] -> tensor of (face, direction)."""
    names = QUARTER_MOVES if names == ["all"] else names
    return torch.tensor([[FACES.index(n[0]), -1 if n.endswith("'") else 1] for n in names])


def next_target(target, action):
    """Integrate the policy output into normalised actuator targets; the wrist (first two) stays put."""
    new = target.clone()
    new[:, 2:] = (target[:, 2:] + ACTION_SCALE * action.clamp(-1, 1)).clamp(-1, 1)
    return new


def observe(q, v, cube_pos, cube_mat, palm_pos, tips, active, angle, speed, goal, target):
    """All inputs batched. active: -1 or face index; angle/speed: clockwise rad and rad/s of the turning layer."""
    b = q.shape[0]
    local_tips = torch.einsum("bti,bij->btj", tips - cube_pos[:, None], cube_mat)
    return torch.cat([
        q, 0.1 * v, 10 * (cube_pos - palm_pos), cube_mat[:, :, :2].reshape(b, 6), 10 * local_tips.reshape(b, 15),
        F.one_hot(active + 1, 7)[:, 1:].float(), angle[:, None], 0.1 * speed[:, None],
        F.one_hot(goal[:, 0], 6).float(), goal[:, 1:].float(), target], 1)
