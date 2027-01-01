"""E36. Transfer the shape of a prior, holding the feasible subspace fixed."""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from mqr.studies.pier_engine import D, REG, Pupil, gradient, require

LIVE = ('keep', 'reset', 'spin', 'diagonal', 'rank8')


def complement(fixed: np.ndarray) -> np.ndarray:
    """Return orthonormal columns for ker(fixed), assuming independent rows."""
    return np.linalg.qr(fixed.T, mode='complete')[0][:, len(fixed):]


def transport(fixed: np.ndarray, seed: int) -> np.ndarray:
    """Generate one Haar rotation/reflection on ker(C) and identity on row(C)."""
    z = complement(fixed)
    d = z.shape[1]
    rng = np.random.default_rng(3600000 + seed)
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    q *= np.where(np.diag(r) >= 0., 1., -1.)
    return np.eye(len(z)) + z @ (q - np.eye(d)) @ z.T


def pack(base: np.ndarray, fixed: np.ndarray, mode: str, seed: int) -> tuple:
    """Persistent prior only. Dense reconstruction during a solve is temporary."""
    if mode == 'reset':
        return (np.array(REG),)
    if mode == 'diagonal':
        return (base.diagonal().copy(),)
    if mode == 'rank8':
        values, vectors = np.linalg.eigh(base)
        floor = values[:-8].mean()
        factors = vectors[:, -8:] * np.sqrt(np.maximum(values[-8:] - floor, 0.))
        return np.array(floor), factors
    if mode == 'spin':
        r = transport(fixed, seed)
        base = r @ base @ r.T
    else:
        require(mode == 'keep', 'unknown prior')
    return (base,)


def dense(parts: tuple) -> np.ndarray:
    """Recover a [106,106] positive definite precision matrix."""
    head = parts[0]
    if head.ndim == 2:
        return head
    if head.ndim == 1:
        return np.diag(head)
    h = np.eye(D) * head
    if len(parts) == 2:
        h += parts[1] @ parts[1].T
    return h


def optimize(center: np.ndarray, precision: np.ndarray, fixed: np.ndarray,
             f: np.ndarray, y: np.ndarray) -> tuple:
    """Damped KKT/Newton solve for a paid prefix, initialized at the feasible center."""
    def objective(v: np.ndarray) -> float:
        u = v - center
        return .5 * (u @ precision @ u) + np.logaddexp(0., -4. * y * (f @ v)).sum() / 1920.

    w = center.copy()
    m = len(fixed)
    cuts = 0
    for i in range(1, 31):
        g, h = gradient(w, center, precision, f, y)
        if m:
            matrix = np.block([[h, fixed.T], [fixed, np.zeros((m, m))]])
            step = np.linalg.solve(matrix, np.r_[g, np.zeros(m)])[:len(w)]
        else:
            step = np.linalg.solve(h, g)
        size = float(np.linalg.norm(step))
        if size < 1.e-6:
            return w, i, size, cuts
        a = 1.
        before = objective(w)
        slope = g @ step
        require(slope > 0., 'descent')
        while objective(w - a * step) > before - 1.e-4 * a * slope:
            a *= .5
            cuts += 1
            require(a >= 1.e-10, 'line search')
        w -= a * step
    raise ArithmeticError('KKT iteration limit')


class Student(Pupil):
    """Shared 106-dimensional ranking weights. A new task keeps half the old displacement."""

    def __init__(self) -> None:
        self.compact = ()
        super().__init__('plain')
        self.iterations = []
        self.backtracks = []

    def branch(self, mode: str, seed: int) -> Student:
        """Fork from the identical source weights, selected constraints, and paid examples."""
        child = deepcopy(self)
        child.transition()
        child.compact = pack(child.base, child.fixed, mode, seed)
        child.base = np.empty(0)
        child.peak = child.size()
        child.updates = 0
        child.backtracks.clear()
        child.iterations.clear()
        child.residuals.clear()
        return child

    def size(self) -> int:
        return super().size() + sum(item.nbytes for item in self.compact)

    def learn(self, x: np.ndarray, ranks: list) -> float:
        """Rank labels are observed only after a move. Each card contains sixteen ranks."""
        require(x.shape == (16, D) and len(ranks) == 16 and
                all(type(r) is int and 0 <= r < 16 for r in ranks) and
                set(ranks) == set(range(max(ranks) + 1)), 'card')
        self.cards.append((x.copy(), np.array(ranks, np.uint8)))
        try:
            precision = dense(self.compact) if self.compact else self.base
            w, n, res, cuts = optimize(self.center, precision, self.fixed, *self.pairs())
            drift = float(np.max(np.abs(self.fixed @ (w - self.center)), initial=0.) / 2.)
            require(drift < 1.e-9 and np.isfinite(w).all(), 'constraint drift')
        except Exception:
            self.cards.pop()
            raise
        self.iterations.append(n)
        self.backtracks.append(cuts)
        self.residuals.append(res)
        self.drift = max(drift, self.drift)
        self.peak = max(self.peak, self.size())
        self.updates += 1
        step = float(np.linalg.norm(w - self.w))
        self.w = w
        return step
