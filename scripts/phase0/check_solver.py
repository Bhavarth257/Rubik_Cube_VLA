"""Phase 0: is the kociemba solution length usable as 'distance to solved' for shallow scrambles?"""
import random
from collections import Counter

import kociemba
import numpy as np

# Facelets in kociemba order URFDLB, each as (position, normal); cube coordinates x=R, y=U, z=F.
FACES = {"U": ([0, 1, 0], [1, 0, 0], [0, 0, 1]), "R": ([1, 0, 0], [0, 0, -1], [0, -1, 0]),
         "F": ([0, 0, 1], [1, 0, 0], [0, -1, 0]), "D": ([0, -1, 0], [1, 0, 0], [0, 0, -1]),
         "L": ([-1, 0, 0], [0, 0, 1], [0, -1, 0]), "B": ([0, 0, -1], [-1, 0, 0], [0, -1, 0])}
stickers = []
for n, right, down in FACES.values():
    n, right, down = map(np.array, (n, right, down))
    stickers += [(tuple(n + c * right + r * down), tuple(n)) for r in (-1, 0, 1) for c in (-1, 0, 1)]
index = {s: i for i, s in enumerate(stickers)}


def quarter(face):
    n = np.array(FACES[face][0])
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    R = np.outer(n, n) - K  # rotation by -90 degrees about n: clockwise seen from outside
    perm = np.arange(54)
    for i, (p, m) in enumerate(stickers):
        if np.dot(p, n) == 1:
            perm[index[tuple(R @ p), tuple(R @ m)]] = i
    return perm


Q = {f: quarter(f) for f in FACES}


def apply(state, moves):
    for mv in moves:
        for _ in range({"": 1, "2": 2, "'": 3}[mv[1:]]):
            state = state[Q[mv[0]]]
    return state


SOLVED = np.array(list("".join(f * 9 for f in FACES)))

if __name__ == "__main__":
    rng = random.Random(0)
    for depth in (1, 3, 5, 10, 20):
        lengths = Counter()
        for _ in range(200):
            moves = []
            while len(moves) < depth:
                f = rng.choice("URFDLB")
                if not moves or moves[-1][0] != f:
                    moves.append(f + rng.choice(["", "'", "2"]))
            s = apply(SOLVED, moves)
            if (s == SOLVED).all():
                continue
            sol = kociemba.solve("".join(s)).split()
            assert (apply(s, sol) == SOLVED).all(), "solution does not solve the cube"
            lengths[len(sol)] += 1
        n = sum(lengths.values())
        print(f"scramble depth {depth:2d}: mean solution {sum(k * v for k, v in lengths.items()) / n:4.1f} moves, "
              f"max {max(lengths)}, longer than scramble {sum(v for k, v in lengths.items() if k > depth) / n:.0%}")
