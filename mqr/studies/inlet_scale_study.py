"""E23 matched controls. The frozen shared prior is in inlet_scale.py."""
from __future__ import annotations

import numpy as np

from mqr.studies.fjord_scale import Learner, Race
from mqr.studies.fjord_scale_return import LocalRace, components
from mqr.studies.inlet_scale import DIMS, SIZE, prior

MAIN = ('soft', 'hard', 'matched', 'product', 'direct', 'flat', 'fixed')
CONTROL = ('soft', 'hard', 'matched')


def _product(addresses: set[int]) -> np.ndarray:
    """Uniform on each seen axis, or the entire axis if that band was unseen."""
    factors = []
    for left, size in zip((0, 8, 16), DIMS):
        present = np.array([j in addresses for j in range(left, left+size)])
        if not present.any():
            present[:] = True
        factors.append(present/present.sum())
    x, y, z = factors
    return x[:, None, None]*y[None, :, None]*z[None, None, :]


def alternative(saved: set[int], mode: str) -> np.ndarray:
    """Change the co-occurrence term only. New floor and repetition weights are shared."""
    if mode not in ('matched', 'product', 'direct'):
        raise ValueError('Unknown ablation')
    atom = {j for j in saved if j < 32}
    groups = components({2*j for j in saved})
    globe = _product(atom.union(*groups))
    triples = np.zeros(DIMS, bool)
    triples.ravel()[[q-32 for q in saved if q >= 32]] = True
    local = globe.copy()
    if mode == 'matched' and groups:
        local = sum(_product(g) for g in groups)/len(groups)
    if mode == 'direct':
        a, b, c = (triples.any(axis=axis) for axis in (2, 1, 0))
        local *= (.45 + a[:, :, None] + b[:, None, :] + c[None, :, :])**3
    local[triples] *= .5
    local /= local.sum()
    p = np.empty(SIZE)
    p[:32] = (.25 if atom else .35)/32
    if atom:
        p[sorted(atom)] += .1/len(atom)
    p[32:] = (.27/1024 + .08*globe + .30*local).ravel()
    return p


class CachedRace(Race):
    """One unsigned prior per trial. A larger observation mask cannot change that prior."""
    mode = 'soft'

    def __init__(self) -> None:
        super().__init__()
        self.table = None

    def prior(self, ids: np.ndarray, saved: set[int], policy: str) -> np.ndarray:
        if self.table is None:
            shapes = {k//2 for k in saved}
            self.table = prior(shapes) if self.mode == 'soft' else alternative(shapes, self.mode)
        return self.table[ids//2]*.5

    def nbytes(self) -> int:
        return super().nbytes() + (0 if self.table is None else self.table.nbytes)


class MatchedRace(CachedRace):
    mode = 'matched'


class ProductRace(CachedRace):
    mode = 'product'


class DirectRace(CachedRace):
    mode = 'direct'


class Student(Learner):
    """Keep E22 feedback, dominance and sleep semantics unchanged."""
    def __init__(self, method: str):
        if method not in MAIN:
            raise ValueError('Unknown method')
        super().__init__({'fixed': 'fifo32', 'flat': 'flat'}.get(method, 'transfer'))
        self.contest = {'soft': CachedRace, 'hard': LocalRace, 'matched': MatchedRace,
                        'product': ProductRace, 'direct': DirectRace, 'flat': Race,
                        'fixed': CachedRace}[method]

