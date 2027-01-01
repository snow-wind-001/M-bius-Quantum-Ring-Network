"""Paid online natural-gradient approximations with finite old-logit retraction."""
from __future__ import annotations

import numpy as np

from mqr.studies.reef_engine import Observation, batch_grad, estimate, pack, prior, require

ARMS = ('shared', 'split', 'matched', 'frozen', 'free', 'isotropic', 'archive',
        'no_history', 'shape', 'fixed')
TEMP = (1., 1.5)
DAMP = 12.
ANCHORS = 3


def seed_state(examples: list, family: int) -> tuple:
    """Only one family of already purchased, non-tied old preferences is visible."""
    w, h, _, _ = estimate(examples, family, (16., 1.)[family], 10, 1.)
    return w, np.linalg.inv(h + DAMP * np.eye(len(w)))


def one(w: np.ndarray, obs: Observation, family: int) -> tuple:
    if family == 0:
        return float(obs.delta @ w), obs.delta
    v, j = batch_grad(w, pack([obs]), family, TEMP[family])
    return float(v[0]), j[0]


class Online:
    """Single evolving field, plus a disjoint head only in the split controls."""

    def __init__(self, kind: str, state: tuple, source: int):
        require(kind in ARMS and source in (0, 1), 'model')
        self.w, self.p = [t.copy() for t in state]
        self.kind, self.source = kind, source
        if kind in ('fixed', 'shape'):
            self.w = prior(len(self.w))
        self.old = self.pending = None
        self.examples = []
        self.targets = np.empty(0)
        self.anchors = None
        self.n = [0, 0]
        self.buys = self.rejected = self.checks = self.retractions = 0
        self.switched = False
        self.drift = 0.
        self.peak = self.size()

    def weights(self, f: int) -> np.ndarray:
        return self.old if f == self.source and self.old is not None else self.w

    def size(self) -> int:
        """Numeric payload including retained features for the protection candidates."""
        n = self.w.nbytes + self.p.nbytes + self.targets.nbytes
        if self.old is not None:
            n += self.old.nbytes
        if self.anchors is not None:
            n += sum(a.nbytes for a in self.anchors)
        return n + sum(a.x.nbytes + a.delta.nbytes + a.proximity.nbytes + 2
                       for a, _ in self.examples)

    def switch(self) -> None:
        require(not self.switched and not self.pending, 'switch')
        self.switched = True
        if self.kind in ('matched', 'split'):
            self.old = self.w.copy()
            self.w = prior(len(self.w))
            self.p = np.eye(len(self.w)) / DAMP
        if self.kind == 'isotropic':
            self.p = np.eye(len(self.w)) * self.p.trace() / len(self.w)
        if self.examples:
            candidates = []
            for i, (a, y) in enumerate(self.examples):
                z, g = one(self.w, a, self.source)
                if z * y > 0:
                    candidates.append((abs(z), i, g))
            selected, grads = [], []
            for _, i, g in sorted(candidates):
                if np.linalg.matrix_rank(np.array(grads + [g])) > len(grads):
                    selected.append(self.examples[i][0])
                    grads.append(g)
                if len(grads) == ANCHORS:
                    break
            if selected:
                self.anchors = pack(selected)
                self.targets = self.constraint(self.w)[0]
                self.peak = max(self.peak, self.size())
            self.examples.clear()
        self.peak = max(self.peak, self.size())

    def constraint(self, w: np.ndarray) -> tuple:
        return batch_grad(w, self.anchors, self.source, TEMP[self.source])

    def offer(self, a: Observation, code: int, review: bool = False,
              paired: bool | None = None, base: float | None = None) -> tuple:
        """Commit an action and a fee on visible evidence only."""
        require(code in range(4) and self.pending is None, 'order')
        f, direction = code // 2, 1 - 2 * (code % 2)
        if not self.switched and f != self.source:
            self.switch()
        v, g = one(self.weights(f), a, f)
        if self.kind == 'fixed':
            v = base
        pick = int(direction * (v if v != 0 else a.fallback) > 0)
        buy = self.n[f] < 4 or (self.n[f] + 1) % 4 == 0 or abs(v) < .75
        if paired is not None:
            buy = paired
        if review or self.kind in ('shape', 'fixed') or (
                self.kind == 'frozen' and self.switched) or (
                self.kind == 'archive' and not self.switched):
            buy = False
        self.pending = a, f, direction * (2 * pick - 1), v, g, bool(buy)
        self.n[f] += int(not review)
        return pick, bool(buy), v * direction

    def project(self, step: np.ndarray) -> np.ndarray:
        """Correct to the finite old scores after a tangent-space Fisher step."""
        if self.anchors is None:
            return step
        _, a = self.constraint(self.w)
        pa = self.p @ a.T
        step = step - pa @ np.linalg.solve(a @ pa, a @ step)
        w = self.w + step
        for _ in range(9):
            z, a = self.constraint(w)
            self.checks += 1
            residue = self.targets - z
            err = float(np.max(np.abs(residue)))
            if err <= 1.e-11:
                self.drift = max(self.drift, err)
                return w - self.w
            pa = self.p @ a.T
            w += pa @ np.linalg.solve(a @ pa, residue)
            self.retractions += 1
        self.rejected += 1
        return np.zeros_like(step)

    def settle(self, outcome: int | None) -> float:
        """Use signed correctness and public direction, discard equalities after charging."""
        require(self.pending is not None, 'no pending request')
        a, f, orient, z, g, buy = self.pending
        require((buy and type(outcome) is int and outcome in (-1, 0, 1))
                or (not buy and outcome is None), 'payment')
        self.pending = None
        self.buys += int(buy)
        if not outcome:
            return 0.
        target = int(outcome * orient > 0)
        p = 1. / (1. + np.exp(-np.clip(z, -50., 50.)))
        v = self.p @ g
        curvature = p * (1 - p)
        self.p -= np.outer(v, v) * (curvature / (1 + curvature * (g @ v)))
        step = self.project((self.p @ g) * (target - p))
        self.w += step
        if not self.switched and self.kind in ('shared', 'isotropic', 'no_history'):
            self.examples.append((a, outcome * orient))
            self.peak = max(self.peak, self.size())
        return float(np.linalg.norm(step))

