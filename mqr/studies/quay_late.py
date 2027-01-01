"""Query selection after the first twelve purchases."""
from __future__ import annotations

import random
import numpy as np

from mqr.studies.loom_filter import unit
from mqr.studies.quay_student import Belief, probabilities
from mqr.studies.quay_stream import Stream

VARIANTS = ('aim','carry','confident','spread','cold','split','coupled','random')


def reward(belief: Belief, deltas: np.ndarray) -> np.ndarray:
    """Expected increase of the best unit-direction reward for every row of [n,12]."""
    x = deltas/np.maximum(np.linalg.norm(deltas,axis=1,keepdims=True),1.e-14)
    u = x @ belief.cov
    sd = np.sqrt((x*u).sum(axis=2)+.08**2)
    t = (belief.m@x.T)/sd
    weighted = belief.pi[:,None]
    a = (weighted*probabilities(t)).T @ belief.m
    a += ((weighted*np.exp(-.5*t*t)/np.sqrt(2*np.pi)/sd)[:,:,None]*u).sum(0)
    m = belief.pi@belief.m
    return np.linalg.norm(a,axis=1)+np.linalg.norm(m-a,axis=1)-np.linalg.norm(m)


class Late(Stream):
    """Stage two selects new questions without observing any actual or hypothetical verdict."""

    def __init__(self, channels, addresses: dict, variant: str = 'aim'):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(channels,addresses,variant if variant in ('cold','split','coupled') else 'carry')
        self.variant = variant

    def propose(self, delta: np.ndarray, *, force: bool = False) -> tuple:
        choice,ask = super().propose(delta,force=force)
        if self.variant!='carry' and self.belief is not None and self.belief.n>=12 and not force:
            _,stats = self.pending
            p = float(self.belief.pi @ stats[0])
            ask = min(p,1.-p)>=.20
            self.pending = ask,stats
        return choice,ask

    def select(self, contrasts: np.ndarray, seed: int) -> int:
        if self.pending is None or not self.pending[0]:
            raise ValueError('No paid comparison available')
        if self.belief.n<12:
            return self.design(contrasts)
        if self.variant=='spread':
            j = int(self.belief.value(contrasts).argmax())
        elif self.variant=='random':
            j = random.Random(seed).randrange(len(contrasts))
        elif self.variant in ('carry','confident'):
            raise ValueError('Actual points only')
        else:
            j = int(reward(self.belief,contrasts).argmax())
        self.pending = True,self.belief.predict(unit(contrasts[j]))
        return j
