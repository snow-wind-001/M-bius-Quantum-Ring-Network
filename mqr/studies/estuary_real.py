"""Discrete preference filtering and value of binary feedback, E21."""
from __future__ import annotations

import numpy as np

from mqr.studies.delta_real import CODES, checked, rotate


def table(features: np.ndarray, rates: np.ndarray, bias: float, spread: float) -> np.ndarray:
    """Return Bernoulli likelihoods [film, threshold, profile] with a calibrated prior mean."""
    rng = np.random.default_rng(21109)
    latent = rng.normal(size=(features.shape[1], 32))
    latent /= np.sqrt(np.mean(latent**2, axis=1, keepdims=True))
    latent[0] *= bias
    latent[1:] *= spread
    z = features @ np.column_stack((latent, -latent))
    shift = np.log(rates / (1. - rates))
    for _ in range(12):
        probs = 1. / (1. + np.exp(-shift[:, :, None] - z[:, None]))
        err = probs.mean(2) - rates
        if np.max(abs(err)) < 1.e-12:
            break
        shift -= np.clip(err / (probs * (1. - probs)).mean(2), -2., 2.)
    checked(np.max(abs(err)) < 1.e-10, 'unstable calibration')
    return probs


def value(q: np.ndarray, tests: np.ndarray, offers: np.ndarray) -> np.ndarray:
    """Expected reduction in Brier risk [user, offer] under conditional independence.

    q [n,d] is a posterior. tests [n,m,d] and offers [n,k,d] contain Bernoulli
    probabilities given each hidden profile. No realized correct answers enter.
    """
    centered = tests - (q[:, None] * tests).sum(2, keepdims=True)
    cov = (q[:, None] * offers) @ centered.transpose(0, 2, 1)
    p = (q[:, None] * offers).sum(2)
    return np.mean(cov**2, 2) / (p * (1. - p))


def request(q: np.ndarray, probes: np.ndarray, films: np.ndarray,
            cuts: np.ndarray, mode: str = 'active', fixed: int = 0) -> tuple:
    """Commit each offer before the next one. Never read current-course answers."""
    ref = value(q, probes, probes).mean(1)
    first = value(q, probes, films[:, :1])[:, 0]
    score = (first + ref) / 2.
    count = (np.full(len(q), fixed) if fixed else
             1 + (score[:, None] >= cuts).sum(1))
    checked(np.all((1 <= count) & (count <= 4)), 'out-of-range fee')
    checked(mode in ('uniform', 'active'), 'unknown request mode')
    ask = np.ones((len(q), 4), dtype=bool)
    left = count - 1
    for j in range(1, 4):
        if mode == 'uniform':
            buy = j * (count - 1) // 3 > (j - 1) * (count - 1) // 3
        else:
            best = value(q, probes, films[:, j:j+1])[:, 0] >= ref
            buy = (left > 0) & ((left == 4 - j) | best)
        ask[:, j] = buy
        left -= buy
    checked(np.all(left == 0), 'missing paid verdict')
    return ask, score


def posterior(q: np.ndarray, likelihood: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Update selected people only, using one binary receipt each."""
    w = q * np.where(y[:, None], likelihood, 1. - likelihood)
    return w / w.sum(1, keepdims=True)


class Filter:
    """Per-user posterior on a signed cyclic shift with three orthogonal archives."""
    def __init__(self, users: int, d: int, ring: bool = True):
        self.memory = np.zeros((users, 4, d))
        self.state = np.full((users, d), 1. / d)
        self.ring = ring
        self.phase = 0
        self.distance = 0.
        self.paid = 0

    def current(self) -> np.ndarray:
        return rotate(self.state, -self.phase) if self.ring else self.state.copy()

    def begin(self, discount: float) -> None:
        self.state = discount * self.current() + (1. - discount) / self.state.shape[1]
        self.phase = 0

    def pay(self, likelihood: np.ndarray, outcome: np.ndarray, selected: np.ndarray) -> None:
        """Take likelihood and outcome ONLY for selected rows. Others only rotate."""
        checked(len(outcome) == selected.sum() == len(likelihood), 'missing paid row')
        old = self.current()[selected]
        if self.ring:
            self.phase += 1
            self.state = rotate(self.state, 1)
            likelihood = np.roll(likelihood, self.phase, axis=1)
        s = self.state[selected] * np.where(outcome[:, None], likelihood, 1. - likelihood)
        self.state[selected] = s / abs(s).sum(1, keepdims=True)
        self.distance += float(np.linalg.norm(self.current()[selected] - old, axis=1).sum())
        self.paid += len(outcome)

    def save(self, task: np.ndarray) -> None:
        residual = self.current() - self.read(task)
        self.memory += CODES[task, :, None] * residual[:, None]

    def read(self, task: np.ndarray) -> np.ndarray:
        return np.einsum('ni,nij->nj', CODES[task], self.memory[:len(task)])
