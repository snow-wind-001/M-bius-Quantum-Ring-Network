"""One-step preference value in the post-design, real-action part of a lesson."""
from __future__ import annotations

import numpy as np

from mqr.studies.quay_student import probabilities, Belief
from mqr.studies.quay_stream import Stream

PRICE = .028
METHODS = ('value','carry','cold','split','coupled','twelve','confident')


def value(belief: Belief, stats: tuple) -> float:
    """Expected increase in optimal expected unit-vector reward. No revealed label."""
    _,z,u = stats
    m = belief.pi @ belief.m
    phi = np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    a = (belief.pi*probabilities(z))@belief.m+(belief.pi*phi)@u
    return float(np.linalg.norm(a)+np.linalg.norm(m-a)-np.linalg.norm(m))


class Priced(Stream):
    """The first 12 purchases use the unmodified mixed query rule."""

    def __init__(self, channels, addresses: dict, method: str = 'value'):
        if method not in METHODS:
            raise ValueError(method)
        super().__init__(channels,addresses,method if method in ('cold','split','coupled') else 'carry')
        self.method = method
        self.rejected = self.considered = 0
        self.sample = None

    def propose(self, delta: np.ndarray, *, force: bool = False) -> tuple:
        action,ask = super().propose(delta,force=force)
        if force or self.belief is None or self.belief.n<12:
            return action,ask
        _,stats = self.pending
        if self.sample is not None:
            ask = self.turn in self.sample
        elif ask:
            self.considered += 1
            if self.method in ('value','cold'):
                ask = value(self.belief,stats)>=PRICE
            elif self.method=='confident':
                p = float(self.belief.pi @ stats[0])
                ask = min(p,1.-p)>=.20
            elif self.method=='twelve':
                ask = False
            self.rejected += int(not ask)
        self.pending = ask,stats
        return action,ask
