"""The expert's task: turn one given face by a quarter. Shared by the GPU trainer and the CPU evaluator/viewer.

Goal: (face index, direction) with direction +1 clockwise, -1 counter-clockwise.
Action: 18 changes of the finger/thumb targets, so the recorded VLA action stays the absolute 20-dim target.
"""
import itertools

import numpy as np
import torch
import torch.nn.functional as F

from envs.cube_model import FACES, NORMALS, QUARTER_MOVES

TIPS = ["rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal", "rh_thdistal"]
N_ACT, N_OBS = 18, 107
ACTION_SCALE = 0.25  # largest change of a normalised target per control step
MAX_STEPS = 80  # per quarter turn (4 s)


def _symmetries():
    out = []
    for axes, signs in itertools.product(itertools.permutations(range(3)), itertools.product((1, -1), repeat=3)):
        rot = np.zeros((3, 3))
        rot[range(3), axes] = signs
        if np.linalg.det(rot) > 0:
            out.append(rot)
    return np.array(sorted(out, key=lambda r: -np.trace(r)))  # the identity comes first


# A cube looks the same from 24 orientations. The policy always sees the one nearest to the start pose, with the faces
# renamed to match, so a cube that rolled by 90 degrees is a fresh cube to it.
SYMMETRIES = torch.tensor(_symmetries(), dtype=torch.float32)
RENAMED = torch.tensor([[int(np.argmax(NORMALS @ (r.T @ n))) for n in NORMALS] for r in SYMMETRIES.double().numpy()])


def nearest_symmetry(mat, start):
    """Which of the 24 orientations of the cube is nearest to `start`, and how far off it is (rad). Batched."""
    trace = torch.einsum("bij,sjk,ik->bs", mat, SYMMETRIES.to(mat), start)
    best, which = trace.max(1)
    return which, ((best - 1) / 2).clamp(-1, 1).acos()


def parse_goals(names):
    """["F", "F'"] or ["all"] -> tensor of (face, direction)."""
    names = QUARTER_MOVES if names == ["all"] else names
    return torch.tensor([[FACES.index(n[0]), -1 if n.endswith("'") else 1] for n in names])


def next_target(target, action):
    """Integrate the policy output into normalised actuator targets; the wrist (first two) stays put."""
    new = target.clone()
    new[:, 2:] = (target[:, 2:] + ACTION_SCALE * action.clamp(-1, 1)).clamp(-1, 1)
    return new


def observe(q, v, cube_pos, cube_mat, palm_pos, tips, active, angle, speed, goal, target, symmetry):
    """All inputs batched. active: -1 or face index; angle/speed: clockwise rad and rad/s of the turning layer."""
    b = q.shape[0]
    cube_mat, renamed = cube_mat @ SYMMETRIES.to(cube_mat)[symmetry], RENAMED.to(symmetry.device)[symmetry]
    active = torch.where(active >= 0, renamed.gather(1, active.clamp(min=0)[:, None])[:, 0], -1)
    goal = torch.stack([renamed.gather(1, goal[:, :1])[:, 0], goal[:, 1]], 1)
    local_tips = torch.einsum("bti,bij->btj", tips - cube_pos[:, None], cube_mat)
    return torch.cat([
        q, 0.1 * v, 10 * (cube_pos - palm_pos), cube_mat[:, :, :2].reshape(b, 6), 10 * local_tips.reshape(b, 15),
        F.one_hot(active + 1, 7)[:, 1:].float(), angle[:, None], 0.1 * speed[:, None],
        F.one_hot(goal[:, 0], 6).float(), goal[:, 1:].float(), target], 1)
