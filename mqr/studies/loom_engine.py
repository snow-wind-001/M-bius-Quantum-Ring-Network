"""E32. Curvature-based acquisition on public 10×10 boards, with cumulative guards."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.arc_engine import L, R, Ranker, initial, require

D = 417
BASE = np.r_[np.full(23, .25), np.full(30, 4.), np.full(20, .25),
             np.full(56, 4.), np.ones(288)]
LOCAL = np.r_[23:53,73:115]


def extend(rows: np.ndarray) -> np.ndarray:
    """Lift [...,129] public point features to [...,417] using four local gates."""
    x = rows.astype(float, copy=False)
    require(x.shape[-1] == 129, 'spatial features')
    g = np.stack((x[...,0]+x[...,1], x[...,10], x[...,16], x[...,19]), -1)
    y = x[...,LOCAL].clip(0.,1.)
    z = ((g[..., :, None]-.5)*y[..., None, :]).reshape(*x.shape[:-1], -1)
    return np.concatenate((x, .5*z), axis=-1)


class Learner(Ranker):
    """One 417-vector, a positive definite normal matrix and up to six exact scores."""

    def __init__(self):
        super().__init__()
        self.w = np.r_[initial(),np.zeros(288)]
        self.precision = np.diag(BASE)
        self.rhs = BASE*self.w
        self.fixed = np.empty((0,D))
        self.peak = self.size()

    def protect(self, last: bool, enabled: bool = True) -> None:
        """Bind correct old-score comparisons at current weights without refitting old labels."""
        require(not self.changed, 'unexpected boundary')
        if enabled:
            valid = [x for x, y in self.history if (x @ self.w)*y > 0.]
            goal = len(self.fixed)+3
            for x in sorted(valid, key=lambda row: abs(row @ self.w)):
                test = np.vstack((self.fixed,x))
                if np.linalg.cond(test) < 1.e4:
                    self.fixed = test
                    self.targets = np.append(self.targets, x @ self.w)
                if len(self.fixed) == goal:
                    break
        self.peak = max(self.peak, self.size())
        self.history.clear()
        self.changed = last

    def utility(self, x: np.ndarray) -> tuple:
        """Relative design variance and uncertain-pair weight. No verdict is consumed."""
        gram = x @ np.linalg.solve(self.precision, x.T)
        prior = (x/BASE) @ x.T

        def differences(g: np.ndarray) -> np.ndarray:
            return g[L,L]+g[R,R]-2.*g[L,R]

        v = differences(gram).clip(0.)
        margin = (x[R]-x[L]) @ self.w
        fraction = float(v.sum()/max(1.e-12, differences(prior).sum()))
        require(0 <= fraction <= 1.+1.e-9, 'design variance')
        return fraction, float(np.mean(v*np.exp(-2.*np.abs(margin))))


@dataclass
class Schedule:
    """Report next game's integer quota using the last completed teaching game only."""
    k: int = 8
    threshold: float = 0.

    def buy(self, merit: float, used: int, turn: int) -> bool:
        remaining = self.k-used
        require(0 <= turn < 8 and 0 <= remaining <= 8-turn, 'invalid progress')
        return remaining > 0 and (remaining == 8-turn or merit > self.threshold)

    def finish(self, recent: list) -> None:
        require(len(recent) == 8, 'incomplete teaching game')
        variance, merit = np.array(recent).T
        self.k = int(np.clip(np.floor(8.*variance.mean()/.18+.5),1,8))
        self.threshold = float(np.quantile(merit,1.-self.k/8.))
