"""Transfer a small residual on a frozen map. No current teacher information."""
from __future__ import annotations

import numpy as np

from mqr.studies.tidal_engine import DIST, logits, masses, prior, require

DIM = 12
ARMS = ('shared', 'split', 'matched', 'frozen', 'demo', 'free', 'bit', 'board',
        'shape', 'fixed')
RIDGE = 12.


def margins(profile: tuple, pair: list, networks: list, muted: bool = False) -> np.ndarray:
    """Two [12] signed, antisymmetric residual feature rows. Row 0 means probability."""
    x, legal, o = profile
    if muted:
        x = x.copy()
        x[:, 19:23], x[:, 72], x[:, -12:-2] = 0., 0., 0.
    geo = x[:, :73] @ prior(73)
    field = np.mean([logits(x, w) for w in networks], 0) if networks else geo
    blend = .5 * (geo + field)
    # Linearization of the two-side log ratio for interpretable score perturbations.
    coords = np.column_stack([blend, field - geo, x[:, [0, 1, 9, 11, 13, 14, 19, 20, 23, 38]]])
    a, b = pair
    side = DIST[a] - DIST[b]

    def soft(sign: int):
        selected = legal & (side * sign > 0)
        u = blend[selected] / .75
        p = np.exp(u - u.max())
        return p @ coords[selected] / (.75 * p.sum())
    h = np.stack([coords[b] - coords[a], soft(1) - soft(-1)])
    h[:, 0] = masses(blend, pair, legal, .75)
    h[:, 1] *= .5
    return np.clip(h, -4., 4.)


def initial() -> np.ndarray:
    return np.eye(DIM)[0]


class Student:
    """Online residual with protected paid source logits and no implicit feedback."""

    def __init__(self, kind: str, source: int):
        require(kind in ARMS and source in (0, 1), 'kind')
        self.kind, self.source = kind, source
        self.w = initial()
        self.p = np.eye(DIM) / RIDGE
        self.snap = self.pending = None
        self.buys = 0
        self.n = [0, 0]
        self.drift = self.removed = 0.
        self.checks = 0
        self.examples = []
        self.anchors = np.empty((0, DIM))
        self.targets = np.empty(0)
        self.peak = self.size()

    def size(self) -> int:
        return (self.w.nbytes + self.p.nbytes + self.anchors.nbytes + self.targets.nbytes +
                sum(x.nbytes + 1 for x, _ in self.examples) +
                (self.snap.nbytes if isinstance(self.snap, np.ndarray) else 0))

    def weights(self, family: int) -> np.ndarray:
        return self.snap if family == self.source and isinstance(self.snap, np.ndarray) else self.w

    def switch(self) -> None:
        require(self.pending is None and self.snap is None, 'switch')
        if self.kind in ('split', 'matched'):
            self.snap = self.w.copy()
            self.w = initial()
            self.p = np.eye(DIM) / RIDGE
        else:
            self.snap = True
            if self.kind in ('shared', 'bit', 'board'):
                candidates = sorted([(abs(self.w @ x), i) for i, (x, y) in
                                     enumerate(self.examples) if self.w @ x * y > 0.])
                fixed = []
                for _, i in candidates:
                    probe = np.array(fixed + [self.examples[i][0]])
                    if np.linalg.cond(probe) < 1.e4:
                        fixed.append(probe[-1])
                    if len(fixed) == 3:
                        break
                if fixed:
                    self.anchors = np.array(fixed)
                    self.targets = self.anchors @ self.w
        self.examples.clear()
        self.peak = max(self.peak, self.size())

    def offer(self, x: np.ndarray, code: int, fallback: int, review: bool = False,
              paired: bool | None = None) -> tuple:
        require(self.pending is None and code in range(4) and fallback in (-1, 1), 'offer')
        f = code // 2
        if f != self.source and self.snap is None:
            self.switch()
        v = float(self.weights(f) @ x)
        sign = 1 - 2 * (code % 2)
        pick = int(sign * (v or fallback) > 0)
        ask = self.n[f] < 4 or (self.n[f] + 1) % 4 == 0 or abs(v) < .75
        if paired is not None:
            ask = paired
        if review or self.kind in ('shape', 'fixed', 'demo') or (
                self.kind == 'frozen' and self.snap is not None):
            ask = False
        self.pending = x, sign * (2 * pick - 1), v, ask
        self.n[f] += int(not review)
        return pick, ask, sign * v

    def settle(self, result: int | None) -> float:
        require(self.pending is not None, 'pending')
        x, sign, z, paid = self.pending
        require((paid and type(result) is int and result in (-1, 0, 1)) or
                (not paid and result is None), 'fee')
        self.pending = None
        self.buys += int(paid)
        if not result:
            return 0.
        y = sign * result
        q = 1. / (1. + np.exp(-np.clip(z, -50., 50.)))
        v = self.p @ x
        a = q * (1 - q)
        self.p -= np.outer(v, v) * (a / (1 + a * (x @ v)))
        step = self.p @ x * (int(y > 0) - q)
        if len(self.targets):
            pa = self.p @ self.anchors.T
            offset = pa @ np.linalg.solve(self.anchors @ pa, self.anchors @ step)
            self.removed += float(np.linalg.norm(offset))
            step -= offset
            self.checks += 1
            self.drift = max(self.drift, float(abs(self.anchors @ (self.w + step) -
                                                   self.targets).max()))
            require(self.drift <= 1.e-9, 'old logit')
        self.w += step
        if self.snap is None and self.kind in ('shared', 'bit', 'board'):
            self.examples.append((x.copy(), y))
            self.peak = max(self.peak, self.size())
        return float(np.linalg.norm(step))
