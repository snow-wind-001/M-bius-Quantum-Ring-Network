"""E22. Small spatial policy proxy and online binary feedback over uncertain instructions."""
from __future__ import annotations

import numpy as np

from mqr.go import GoBoard
from mqr.studies.keel_agent import Delay

POINTS = np.arange(100)
R, C = POINTS // 10, POINTS % 10
D = (R[:, None] - R)**2 + (C[:, None] - C)**2
EDGE = np.minimum.reduce((R, C, 9 - R, 9 - C))
SHELLS = np.array([D == k for k in (1, 2, 4, 5, 8, 9, 10, 13, 16, 17, 18, 20, 25)])
RINGS = np.array([D <= k for k in (2, 5, 10)])
ADJ = (D == 1).astype(float)
STATIC = np.stack([(EDGE == i).astype(float) for i in range(5)] +
                  [np.minimum(R, 9 - R) * np.minimum(C, 9 - C) / 16.,
                   ((R - 4.5)**2 + (C - 4.5)**2) / 40.,
                   np.maximum(abs(R - 4.5), abs(C - 4.5)) / 4.5], 1)
COARSE = STATIC.shape[1] + 1
HISTORY = 8


def bisectors(pairs: np.ndarray) -> np.ndarray:
    """Binary [pair, reference] outcomes for a *near* instruction. Row-major tie break."""
    pairs = np.asarray(pairs)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer)
            or np.any((pairs < 0) | (pairs >= 100)) or np.any(pairs[:, 0] == pairs[:, 1])):
        raise ValueError('Expected distinct 10x10 candidates')
    price = D[pairs] * 100 + pairs[:, :, None]
    return price[:, 1] < price[:, 0]


def spatial(b: GoBoard, delay: Delay) -> tuple[np.ndarray, np.ndarray]:
    """Build invariant per-site public features [100,d] and legal mask [100]."""
    if b.size != 10 or len(delay.rows) != HISTORY or min(delay.rows) < 1 or max(delay.rows) > 100:
        raise ValueError('Expected eight observed points')
    a = np.asarray(b.board)
    phase = len(b.move_history) / 48.
    legal = np.zeros(100, bool)
    legal[b.legal_moves(include_pass=False)] = True
    parts = [STATIC, np.full((100, 1), phase)]
    occupied = np.zeros(100, bool)
    groups = []
    for start in np.flatnonzero(a):
        if occupied[start]:
            continue
        group, libs = b._group_and_liberties(b.board, int(start))
        occupied[list(group)] = True
        groups.append((list(group), list(libs), b.board[start]))
    for color in (b.to_play, -b.to_play):
        same = (a == color).astype(float)
        nearest = np.where(same[None, :], D, 1000).min(1)
        # Adjacent healthy, in-atari and multi-stone chains, counted once per group.
        tactic = np.zeros((100, 8))
        for stones, libs, owner in groups:
            if owner != color:
                continue
            k = min(4, len(libs)) - 1
            tactic[libs, k] += 1.
            tactic[libs, 4+k] += np.sqrt(len(stones))
        neighborhood = SHELLS @ same
        density = (RINGS @ same) / np.maximum(RINGS.sum(2), 1)
        tight = ADJ @ same
        pieces = np.stack((np.minimum(5., np.sqrt(nearest)) / 5.,
                           ADJ @ (same * (ADJ @ same)),
                           ADJ @ (same * (ADJ @ (a == -color).astype(float))),
                           tight * density[2],
                           (D == 2) @ (same * (ADJ @ same))), 1)
        parts.extend((neighborhood.T, density.T, tactic, pieces))
    # Degree of contact, and whether free neighbours have room to escape.
    free = (a == 0).astype(float)
    groups_at_risk = [(libs[0], len(stones)) for stones, libs, owner in groups
                      if len(libs) == 1 and owner == -b.to_play]
    captures = np.zeros(100)
    for pos, size in groups_at_risk:
        captures[pos] += size
    parts.append(np.stack((ADJ @ free, ADJ @ (free * (ADJ @ free)),
                           captures, np.log1p(captures)), 1))
    # The eight entries originate only in the signed delay buffer.
    last = D[:, np.asarray(delay.rows) - 1]
    parts.append(np.exp(-last/4.))
    return np.column_stack(parts).astype(np.float32), legal


def distribution(field: np.ndarray, valid: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    """[sites] to [temperature, sites]. Mask before normalizing, no teacher access."""
    if not valid.any() or (temperatures <= 0.).any():
        raise ValueError('Impossible reference distribution')
    z = np.where(valid[None, :], field[None, :] / temperatures[:, None], -np.inf)
    v = np.exp(z - z.max(1, keepdims=True))
    return v / v.sum(1, keepdims=True)

# The signs refer to the randomized slots the learner observes, not the teacher's order.
POLARITIES = np.array([[1., -1.], [-1., 1.]])
INDEPENDENT = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
TEMPERATURES = np.array([.5, .75, 1., 1.5, 2.])
PRIOR = np.array([.1, .2, .4, .2, .1])


def predict(weights: list, x: np.ndarray, valid: np.ndarray, temp: float) -> np.ndarray:
    """Three linear layers evaluated on CPU, output [5,100]."""
    z = x[:, :weights[0].shape[-1]]
    for i in range(0, len(weights), 2):
        z = z @ weights[i].T + weights[i+1]
        if i < len(weights) - 2:
            z = z / (1. + np.exp(-np.clip(z, -60., 60.)))
    return distribution(z[:, 0], valid, TEMPERATURES * temp)


class Evidence:
    """Joint posterior on spatial calibration and cue interpretation per task."""
    def __init__(self, margins: np.ndarray, past: Evidence | None = None,
                 complementary: bool = True, point: bool = False):
        if margins.shape != (2,) or not np.isfinite(margins).all():
            raise ValueError('Two instruction margins required')
        self.signs = POLARITIES if complementary else INDEPENDENT
        logits = np.clip(self.signs @ margins / 2., -1.2, 1.2)
        mass = np.exp(logits)
        temp = PRIOR if past is None else .9 * past.joint.sum(0) + .1 * PRIOR
        if point:
            temp = np.array([0., 0., 1., 0., 0.])
        self.joint = (mass/mass.sum())[:, None] * temp
        self.pending = None
        self.step = 0.
        self.paid = 0
        self.seen = 0
        self.stop = None

    def read(self) -> np.ndarray:
        """Coefficients [temperature, utterance] for later examination only."""
        return self.joint.T @ self.signs

    def offer(self, near: np.ndarray, slot: int, buy: bool | None) -> tuple[int, bool, float]:
        if self.pending is not None or slot not in (0, 1) or near.shape != (len(PRIOR),):
            raise ValueError('Unexpected request')
        if not np.all((0. <= near) & (near <= 1.)):
            raise ValueError('Invalid probability')
        likelihood = .5 + self.signs[:, slot, None] * (near[None, :] - .5)
        probability = float((self.joint * likelihood).sum())
        action = int(probability > .5)
        self.seen += 1
        if buy is None:
            strength = float(abs(self.joint.sum(0) @ near - .5))
            buy = self.stop is None and (strength >= .18 or (self.seen > 12 and self.paid < 4))
        self.pending = (action, bool(buy), likelihood)
        return action, bool(buy), probability

    def settle(self, ok: bool | None) -> None:
        if self.pending is None:
            raise ValueError('Missing commitment')
        action, paid, p = self.pending
        if (paid and type(ok) is not bool) or (not paid and ok is not None):
            raise ValueError('Undelivered or unpaid verdict')
        if paid:
            answer = action ^ int(not ok)
            q = self.joint * np.clip(p if answer else 1.-p, 1.e-8, 1.)
            q /= q.sum()
            self.step += float(np.linalg.norm(q-self.joint))
            self.joint = q
            self.paid += 1
            if self.stop is None and q.sum(1).max() >= .97:
                self.stop = self.seen
        self.pending = None
