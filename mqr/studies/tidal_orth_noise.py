"""Trace-matched terminal perturbations and paid transfer of uncertain offsets."""

from __future__ import annotations

import numpy as np

from mqr.studies.tidal_orth import DIM, LENGTH, Memory, matrix

CODES = ('spin_clean', 'oblique_clean', 'spin_white', 'oblique_white', 'oblique_scaled',
         'digital')
ALPHA = LENGTH / (LENGTH - 2)
SIGMA = .5


def read(code: str, x: np.ndarray, eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return [game,72] estimates and [72] explained variances. No cue is used."""
    if code not in CODES or eps.shape != (len(x), DIM):
        raise ValueError('Bad code or perturbation')
    if code == 'digital':
        q = Memory('direct')
        return q.read(q.encode(x), np.zeros(len(x), dtype=int)), np.ones(LENGTH)
    mode, condition = code.split('_')
    # Equivalent to scaling every write by the public constant g.
    g = np.sqrt(2. / 17.) if mode == 'oblique' else 1.
    scale = np.full(DIM, g)
    if mode == 'oblique':
        scale[1::2] *= 4.
    std = np.full(DIM, SIGMA if condition != 'clean' else 0.)
    if condition == 'scaled':
        std *= scale
    # Read once. The physical coordinates are rounded FP32 and multiplied by g.
    h = Memory(mode).encode(x).astype(float) * g + eps * std
    b = g * matrix(mode)
    assert np.isclose(np.sum(b**2), DIM)
    decoder = (ALPHA / (ALPHA * scale**2 + std**2))[:, None] * b
    return h @ decoder, np.sum(b * decoder, axis=0)


def shifted(z: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Translate [game,72] absolute coordinates to 72 query-relative hypotheses."""
    return z[np.arange(len(t))[:, None], (t[:, None] + np.arange(LENGTH)) % LENGTH]


class Transfer:
    """One hidden shared shift and a fresh-shift component, with no exam access."""

    def __init__(self, transfer: bool):
        self.transfer = transfer
        self.shared = np.full(LENGTH, 1. / LENGTH)
        self.local = np.ones(LENGTH)
        self.posterior = self.shared.copy()
        self.pending = None
        self.archive = {}
        self.paid = 0

    def estimate(self) -> int:
        return int(self.posterior.argmax())

    def offer(self, scores: np.ndarray, r2: np.ndarray) -> tuple[bool, bool]:
        """Select a program and commit an action and purchase before grading."""
        if (self.pending is not None or scores.shape != (LENGTH,) or r2.shape != (LENGTH,)
                or not np.isfinite(scores).all() or np.any(r2 > 1.) or np.any(r2 < 0)):
            raise ValueError('Bad scores or pending purchase')
        k = self.estimate()
        a = bool(scores[k] > 0.)
        buy = bool(self.posterior[k] < .95)
        self.pending = (a, buy, scores.copy(), r2.copy())
        return a, buy

    def settle(self, correct: bool | None) -> None:
        """Consume only purchased receipts. A missed query must not change evidence."""
        if self.pending is None:
            raise ValueError('No action')
        a, buy, scores, r2 = self.pending
        if (buy and type(correct) is not bool) or (not buy and correct is not None):
            raise ValueError('Receipt mismatch')
        if buy:
            sign = 1. if a == correct else -1.
            if np.all(r2 == 1.):
                odds = scores == sign
            else:
                odds = np.exp(-np.logaddexp(0., -2. * sign * scores / (1. - r2)))
            p = self.posterior * odds
            if not p.sum() > 0.:
                raise ValueError('Inconsistent receipts')
            self.posterior = p / p.sum()
            self.local *= odds
            self.local /= self.local.max()
            self.paid += 1
        self.pending = None

    def finish(self, block: int) -> None:
        """Protect a query group by storing its chosen shift, then refresh the prior."""
        if self.pending is not None or block in self.archive:
            raise ValueError('Unsettled credit or duplicate course')
        self.archive[block] = self.estimate()
        if self.transfer:
            self.shared *= .8 * self.local + .2 * self.local.mean()
            self.shared /= self.shared.sum()
        self.local.fill(1.)
        self.posterior = .8 * self.shared + .2 / LENGTH
