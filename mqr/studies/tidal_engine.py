"""E30. Spatial prior from explicitly charged historical demonstrations."""
from __future__ import annotations

import numpy as np

from mqr.studies.reef_engine import (
    CONTACT, DIST, EDGE, LONG, NEAR, Delay, GoBoard, Observation, prior, require, view,
)


def public(b: GoBoard, d: Delay, pair: list) -> tuple:
    """[100,D] site features, [100] legal mask, and original public field."""
    o = view(b, d, pair)
    legal = np.zeros(100, dtype=bool)
    legal[b.legal_moves(include_pass=False)] = True
    x = np.zeros((100, o.x.shape[1]))
    x[legal] = o.x
    stones = np.array(b.board)
    tactical = []
    for who in (1, -1):
        rows = np.zeros((100, 6))
        groups = np.zeros((100, 5))
        seen = set()
        for p in np.flatnonzero(stones == who):
            if p in seen:
                continue
            group, libs = b._group_and_liberties(b.board, int(p))
            seen.update(group)
            i = min(len(libs), 5) - 1
            rows[list(group), i] = 1
            rows[list(group), 5] = np.log1p(len(group))
            groups[list(libs), i] += 1
        other = (stones == -who) * 1.
        same = (stones == who) * 1.
        tactical.extend((groups, groups.sum(1), CONTACT @ rows, (DIST == 2) @ rows,
                         CONTACT @ (same * (CONTACT @ other)),
                         (DIST == 2) @ (same * (CONTACT @ other))))
    empty = 1. * (stones == 0)
    near = DIST[:, np.asarray(d.rows) - 1]
    own = stones == 1
    enemy = stones == -1
    extra = [x, *tactical, CONTACT @ (empty * (CONTACT @ own)),
             CONTACT @ (empty * (CONTACT @ enemy)), (DIST == 2) @ (empty * (CONTACT @ enemy)),
             (EDGE == LONG), np.exp(-near / 4.), (near[:, 0] == 1), (near[:, 0] == 2),
             NEAR @ (CONTACT @ own * enemy) / 4., (NEAR @ (CONTACT @ enemy * own)) / 4.]
    return np.column_stack(extra).astype(np.float32), legal, o


def logits(x: np.ndarray, weights: list) -> np.ndarray:
    """[sites,d] to [sites]. Apply the same SiLU readout at each location."""
    v = x
    for k in range(0, len(weights), 2):
        v = v @ weights[k].T + weights[k + 1]
        if k + 2 < len(weights):
            v = v / (1. + np.exp(-np.clip(v, -60., 60.)))
    return v[..., 0].astype(float)


def masses(field: np.ndarray, pair: list, legal: np.ndarray, temperature: float) -> tuple:
    """Raw policy margin and strict bisector log odds."""
    a, z = pair
    sign = DIST[a] - DIST[z]
    q = field / temperature
    return float(field[z] - field[a]), float(np.logaddexp.reduce(q[(sign > 0) & legal]) -
                                             np.logaddexp.reduce(q[(sign < 0) & legal]))
