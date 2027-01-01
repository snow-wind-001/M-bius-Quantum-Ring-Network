"""E19 retrospective task transfer. One old vector and one causal target filter."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.harbor_natural import checked
from mqr.studies.keel_human import Personalized


@dataclass(frozen=True)
class Trials:
    """Binary requests. x [n,t,d], baseline, timestamp and outcomes [n,t]."""
    x: np.ndarray
    base: np.ndarray
    time: np.ndarray
    bit: np.ndarray

    def __post_init__(self):
        checked(self.x.ndim == 3 and self.x.shape[:2] == self.time.shape == self.base.shape
                == self.bit.shape and (np.diff(self.time, axis=1) >= 0).all(), 'request shapes')
        checked(np.isfinite(self.x).all() and np.isin(self.bit, [0, 1]).all() and
                ((self.base >= 0) & (self.base <= 1)).all(), 'binary requests')


def task(rows: np.ndarray, x: np.ndarray, votes: np.ndarray, kind: str,
         orientation: np.ndarray | None = None) -> Trials:
    """Compute the specified one-bit replies outside the learner."""
    checked((np.diff(rows[:, :, 3], axis=1) >= 0).all(), 'rating order')
    if kind == 'source':
        movies = rows[:, :, 1]
        return Trials(x[movies], votes[movies, 3:].sum(2), rows[:, :, 3], rows[:, :, 2] >= 4)
    a, b = rows[:, 0::2], rows[:, 1::2]
    checked(a.shape == b.shape, 'pair count')
    if kind == 'stars':
        movies = b[:, :, 1]
        return Trials(x[movies], votes[movies, 4], b[:, :, 3], b[:, :, 2] == 5)
    checked(kind == 'pair' and orientation is not None and orientation.shape == a.shape[:2]
            and orientation.dtype.kind == 'b', 'pair orientation')
    first = np.where(orientation[:, :, None], a, b)
    second = np.where(orientation[:, :, None], b, a)
    left, right = first[:, :, 1], second[:, :, 1]
    z = (x[left]-x[right])/np.sqrt(2.)
    z[:, :, 0] = 1.
    p = (votes[left][:, :, 1:]*votes[right].cumsum(2)[:, :, :-1]).sum(2)
    return Trials(z, p, b[:, :, 3], first[:, :, 2] > second[:, :, 2])


def pay(model: Personalized, items: Trials, j: int) -> float:
    """Commit one bit for every customer in the batch, ask before observing the bit."""
    ask = model.request(items.x[:, j], items.time[:, j], items.base[:, j], 'full')
    checked(ask.all(), 'commitment')
    return model.settle(items.bit[ask, j].astype(float))['online_norm']


def parts(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Group dot products with 18 genres, optional 8 title axes and 8 CF axes."""
    checked(x.shape[-1] in (27, 35) and coef.shape == (len(x), x.shape[-1]), 'group width')
    fields = [slice(0, 1), slice(1, 19)]
    if x.shape[-1] == 35:
        fields.append(slice(19, 27))
    fields.append(slice(-8, None))
    return np.stack([np.einsum('ntd,nd->nt', x[:, :, i], coef[:, i]) for i in fields], 2)


def innovation(model: Personalized, test: Trials) -> np.ndarray:
    """Group scores [n,t,groups+1] at strictly later timestamps."""
    checked(model.pending is None and (test.time > model.clock[:, None]).all(), 'future')
    score = parts(test.x, model.live)
    temp = model.mean[:, -1:]*np.exp(-(test.time-model.clock[:, None])/120.)
    return np.concatenate((score, temp[:, :, None]), 2)


def columns(source: np.ndarray, target: np.ndarray, kind: str) -> np.ndarray:
    """Current source and target projection columns for a single observation window."""
    checked(source.shape[:2] == target.shape[:2] and source.shape[2]+1 == target.shape[2],
            'score groups')
    bias = source[:, :, :1]
    intercept = np.ones_like(bias)
    if kind == 'fresh':
        terms = (intercept, target)
    elif kind == 'bias':
        terms = (intercept, bias, target)
    elif kind == 'scalar':
        terms = (intercept, source, target.sum(2, keepdims=True))
    elif kind == 'group':
        terms = (intercept, source, target)
    elif kind == 'full':
        terms = (intercept, source, target, bias*target)
    else:
        raise ValueError('Unknown transfer')
    return np.concatenate(terms, axis=2)


@dataclass
class Ridge:
    """Sufficient statistics from donor users only. Every price gets equal weight."""
    width: int

    def __post_init__(self):
        self.gram = np.eye(self.width)
        self.gram[0, 0] = 0.
        self.rhs = np.zeros(self.width)

    def add(self, x: np.ndarray, target: np.ndarray, stages: int) -> None:
        checked(x.shape[:2] == target.shape and x.shape[2] == self.width and stages > 0, 'donors')
        flat = x.reshape(-1, self.width)
        self.gram += (flat.T @ flat)/stages
        self.rhs += (flat.T @ target.ravel())/stages

    def fit(self) -> np.ndarray:
        return np.linalg.solve(self.gram, self.rhs)


def directions(coef: np.ndarray, old: np.ndarray, width: int) -> np.ndarray:
    """Learned diagonal factors per customer, including the final temporal coordinate."""
    sizes = [1, 18, 8, 8, 1] if width == 35 else [1, 18, 8, 1]
    d = len(sizes)
    checked(coef.shape == (3*d,) and old.shape[1] == width, 'conditional weights')
    factors = coef[d:2*d]+old[:, :1]*coef[2*d:]
    return np.repeat(factors, sizes, axis=1)


def geometry(step: np.ndarray, coef: np.ndarray, old: np.ndarray) -> tuple:
    """Measure the first target update against the same fitted map with its gate cut."""
    active = directions(coef, old, old.shape[1])*step
    cut = directions(coef, np.zeros_like(old), old.shape[1])*step
    size = np.linalg.norm(active, axis=1)
    fixed = np.linalg.norm(cut, axis=1)
    checked(min(size.min(), fixed.min()) > 0., 'nonzero update')
    cosine = (active*cut).sum(1)/(size*fixed)
    return np.rad2deg(np.arccos(cosine.clip(-1., 1.))), size/fixed
