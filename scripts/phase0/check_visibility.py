"""Phase 0: can a policy that sees only faces U, R, F tell cube states (and the next move) apart?"""
import numpy as np

from check_solver import FACES, Q

MOVES = [q for f in FACES for q in (Q[f], Q[f][Q[f]], Q[f][Q[f]][Q[f]])]
start = np.repeat(np.arange(6, dtype=np.uint8), 9)[None]
key = lambda a: np.ascontiguousarray(a).view(f"V{a.shape[1]}").ravel()

levels, seen = [start], key(start)
for depth in range(1, 6):
    nxt = np.concatenate([levels[-1][:, m] for m in MOVES])
    _, i = np.unique(key(nxt), return_index=True)
    nxt = nxt[i]
    nxt = nxt[~np.isin(key(nxt), seen)]
    levels.append(nxt)
    seen = np.concatenate([seen, key(nxt)])
    states = np.concatenate(levels)
    _, inv, cnt = np.unique(key(states[:, :27]), return_inverse=True, return_counts=True)
    amb = cnt[inv] > 1
    print(f"exactly {depth} moves from solved: {len(nxt):7d} states, "
          f"{amb[-len(nxt):].mean():.1%} share their 3-face view with another state within {depth} moves")
