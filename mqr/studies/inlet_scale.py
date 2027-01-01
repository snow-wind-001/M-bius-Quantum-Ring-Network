"""E23. A positive unsigned prior on 32 atomic and 8 x 8 x 16 composite shapes."""
from __future__ import annotations

import numpy as np

SIZE = 1056
DIMS = (8, 8, 16)


def _affinity(x: np.ndarray, y: np.ndarray, direct: np.ndarray) -> np.ndarray:
    """[p,r] and [q,r] incidence profiles give [p,q] bounded local similarities."""
    u = x / np.sqrt(np.maximum(1., x.sum(axis=1, keepdims=True)))
    v = y / np.sqrt(np.maximum(1., y.sum(axis=1, keepdims=True)))
    return .25*direct + .75*(u @ v.T)


def prior(saved: set[int]) -> np.ndarray:
    """P(shape), float64 [1056]. Each input q is unsigned, matching code 2*q in E22."""
    if any(isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer))
           or not 0 <= q < SIZE for q in saved):
        raise ValueError('Expected unsigned shape IDs from 0 through 1055')
    ids = np.asarray(sorted(saved), dtype=np.int64)
    atoms = ids[ids < 32]
    out = np.empty(SIZE, dtype=np.float64)
    out[:32] = (.25 if atoms.size else .35)/32
    if atoms.size:
        out[atoms] += .10/atoms.size

    triples = np.zeros(DIMS, dtype=bool)
    triples.ravel()[ids[ids >= 32]-32] = True
    active = np.zeros(32, dtype=bool)
    active[atoms] = True
    for offset, axes in ((0, (1, 2)), (8, (0, 2)), (16, (0, 1))):
        group = triples.any(axis=axes)
        block = active[offset:offset+len(group)]
        block |= group
        if not block.any():
            block[:] = True
    possible = active[:8, None, None] & active[None, 8:16, None] & active[None, None, 16:]
    ab, ac, bc = (triples.any(axis=axis) for axis in (2, 1, 0))
    ab_score = _affinity(ac, bc, ab)
    ac_score = _affinity(ab, bc.T, ac)
    bc_score = _affinity(ab.T, ac.T, bc)
    scores = (.45 + ab_score[:, :, None] + ac_score[:, None, :] + bc_score[None, :, :])**3
    # Limit the extra mass earned by a triple merely because it voted for itself.
    scores[triples] *= .5
    scores *= possible
    local = scores/scores.sum()
    product = possible/possible.sum()
    out[32:] = (.27/1024 + .08*product + .30*local).ravel()
    return out

