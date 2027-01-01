"""E23 supplementary hard/soft selection and marginal-preserving controls."""
from __future__ import annotations

from hashlib import sha256
import random

import numpy as np

from mqr.studies.fjord_scale import BANDS, Learner, code_for, lags_of
from mqr.studies.fjord_scale_return import components
from mqr.studies.inlet_scale import DIMS, prior
from mqr.studies.inlet_scale_study import CachedRace, Student, _product, alternative

GATED = ('gate', 'soft', 'shuffled', 'frequency', 'flat')
PLAIN = ('gate', 'soft', 'matched')


def _edges(saved: set[int]) -> list:
    return [lags_of(2*k) for k in sorted(saved) if k >= 32]


def margins(saved: set[int]) -> np.ndarray:
    counts = np.zeros(32, np.int64)
    for edge in _edges(saved):
        counts[list(edge)] += 1
    return counts


def shuffled(saved: set[int]) -> set[int]:
    """Degree-preserving simple hypergraph swaps, seeded by the observed set only."""
    edges = _edges(saved)
    if len(edges) < 2:
        return saved.copy()
    digest = sha256(np.asarray(sorted(saved), dtype='<u2').tobytes()).digest()
    rng = random.Random(digest)
    known = set(edges)
    for _ in range(8*len(edges)):
        i, j = rng.sample(range(len(edges)), 2)
        a, b = list(edges[i]), list(edges[j])
        k = rng.randrange(3)
        a[k], b[k] = b[k], a[k]
        x, y = tuple(a), tuple(b)
        if x in known or y in known:
            continue
        known.remove(edges[i])
        known.remove(edges[j])
        edges[i], edges[j] = x, y
        known.update((x, y))
    return {k for k in saved if k < 32} | {code_for(e, 0)//2 for e in edges}


def gated(saved: set[int]) -> np.ndarray:
    """One data-dependent choice, entirely before the first vote on an opaque lesson."""
    edges = _edges(saved)
    groups = components({2*q for q in saved})
    if not groups:
        return prior(saved)
    mature = [g for g in groups if sum(e[0] in g for e in edges) >= 3]
    if len(mature) == len(groups):
        return prior(saved) if len(groups) == 1 else alternative(saved, 'matched')
    unused = set(range(32)).difference(*mature)
    p = prior(saved)
    p[32:] = .27/1024 + .28*_product(unused).ravel() + (.10/.38)*(p[32:]-.27/1024)
    return p


def relation_control(saved: set[int], method: str) -> np.ndarray:
    """Vary the relation term only, leaving the discount on the actual old addresses."""
    ids = [k-32 for k in saved if k >= 32]
    old = {j for k in saved for j in lags_of(2*k)}
    product = _product(old).ravel()
    base = .27/1024 + .08*product
    if method == 'shuffled':
        fake = shuffled(saved)
        p = prior(fake)
        term = np.maximum(p[32:]-base, 0.)
        term[[k-32 for k in fake if k >= 32]] *= 2.
    elif method == 'frequency':
        p = prior(saved)
        counts = margins(saved)
        if not ids:
            return p
        x, y, z = (counts[list(band)]/len(ids) for band in BANDS)
        term = (x[:, None, None]*y[None, :, None]*z[None, None, :]).ravel()
    else:
        raise ValueError('Unknown relation control')
    term[ids] *= .5
    p[32:] = base + .30*term/term.sum()
    return p


class GateRace(CachedRace):
    mode = 'gate'

    def prior(self, ids: np.ndarray, saved: set[int], policy: str) -> np.ndarray:
        if self.table is None:
            shapes = {k//2 for k in saved}
            self.table = gated(shapes) if self.mode == 'gate' else relation_control(shapes, self.mode)
        return .5*self.table[ids//2]


class Scrambled(GateRace):
    mode = 'shuffled'


class Frequency(GateRace):
    mode = 'frequency'


class Selector(Student):
    def __init__(self, method: str):
        new = dict(gate=GateRace, shuffled=Scrambled, frequency=Frequency)
        if method in new:
            Learner.__init__(self, 'transfer')
            self.contest = new[method]
        else:
            super().__init__(method)

