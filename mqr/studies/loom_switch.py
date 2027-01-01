"""Two competing online filters with fixed-share probabilities on purchased actions."""
from __future__ import annotations

from math import log
import numpy as np

from mqr.studies.loom_bank import Compact
from mqr.studies.loom_balance import probability, Mix

MODES = ('share','mix','always','reset','sensor','matched','queue','full')
RATE = .01


class Tracking(Compact):
    """Compact learner admitting a change of expert between any two paid actions."""

    def __init__(self, channels, mode: str = 'share'):
        if mode not in MODES:
            raise ValueError('Unknown switching rule')
        super().__init__(channels,mode=='queue')
        self.mode = mode
        self.changing = mode in ('share','queue','matched','full')
        self.rate = RATE if self.changing else 0.
        self.optimal = np.full(2,log(2.))
        self.permit = []

    def prior(self, key: tuple) -> tuple:
        if self.mode in ('reset','sensor'):
            return Mix.prior(self,key)
        return super().prior(key)

    def settle(self, correct: bool | None) -> float:
        if self.pending is None:
            raise ValueError('No outstanding action')
        if not self.changing:
            return super().settle(correct)
        choice,x,ask,probs = self.pending
        if not ask:
            if correct is not None:
                raise ValueError('Unpaid verdict')
            self.decline()
            return 0.
        if type(correct) is not bool:
            raise ValueError('Expected boolean verdict')
        target = choice if correct else 1-choice
        loss = -np.log(probs if target else 1-probs)
        self.loss += loss
        if self.paid:
            self.optimal = np.minimum(self.optimal-log(1-self.rate), self.optimal[::-1]-log(self.rate))
        self.optimal += loss[:2]
        if self.loss[2] > min(self.optimal)+1.e-8:
            raise ArithmeticError('Fixed-share loss exceeds the best penalized path')
        prior = self.w
        g = self.rate+(1-2*self.rate)*probability(self.log_ratio+loss[0]-loss[1])
        self.log_ratio = log(g/(1-g))
        for model in self.live:
            model.update(x,target)
        step = float(np.linalg.norm(self.w-prior))
        self.paid += 1
        self.decline()
        return step
