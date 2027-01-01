"""Protect the utility of a paid question if all previously useful directions expire."""
from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np

from mqr.studies.loom_filter import NOISE, WIDTH, unit
from mqr.studies.quay_late import Late
from mqr.studies.quay_student import Belief, probabilities


@dataclass(frozen=True)
class Policy:
    floor: float = 0.
    reserve: float = 0.
    reset: float = 0.
    balance: bool = False
    disagreement: float = 0.
    cold: bool = False


POLICIES = {
    'aim': Policy(), 'cold': Policy(cold=True),
    'level': Policy(balance=True), 'fair': Policy(balance=True,cold=True),
    'reserve': Policy(reserve=.5), 'floor': Policy(floor=.88),
    'cancel': Policy(reset=.48),
    'challenge': Policy(floor=.88,disagreement=.35),
    'watch': Policy(floor=.88,reserve=.5,reset=.48),
    'check': Policy(floor=.88,reserve=.5,reset=.48,disagreement=.35),
    'paired': Policy(floor=.88,reserve=.5,reset=.48,balance=True),
}


def acquisition(b: Belief, alternatives: np.ndarray) -> tuple:
    """For [pairs,12] unit x, return J under no reuse, J under mixture and prediction gap."""
    u = alternatives @ b.cov
    sd = np.sqrt((u*alternatives).sum(2)+NOISE**2)
    t = (b.m@alternatives.T)/sd
    phi = np.exp(-.5*t*t)/np.sqrt(2*pi)
    pred = probabilities(t)
    p = b.pi @ pred
    centered = (b.pi[:,None]*pred).T @ (b.m-b.pi@b.m)
    centered += ((b.pi[:,None]*phi/sd)[:,:,None]*u).sum(0)
    total = (centered**2).sum(1)/np.maximum(p*(1.-p),1.e-12)
    u0 = (phi[0]/sd[0])[:,None]*u[0]
    cold = (u0**2).sum(1)/np.maximum(pred[0]*(1.-pred[0]),1.e-12)
    return cold,total,np.abs(pred[0]-p)


def balanced(w: np.ndarray) -> np.ndarray:
    """Use the simulated teacher's equal block scale. Real users need not have this property."""
    blocks = w.reshape(2,WIDTH)
    return unit((blocks/np.maximum(np.linalg.norm(blocks,axis=1,keepdims=True),1.e-14)).ravel())


class Pier(Late):
    """Retain a cold model in the nine-way learner. Updates only use the purchased answer."""

    def __init__(self, channels, addresses: dict, variant: str = 'watch', *, config: Policy | None = None):
        self.rule = POLICIES[variant] if config is None else config
        if any(not 0.<=x<=1. for x in (self.rule.floor,self.rule.reserve,self.rule.reset,
                                        self.rule.disagreement)):
            raise ValueError('Invalid rule')
        super().__init__(channels,addresses,'cold' if self.rule.cold else 'aim')
        self.variant = variant
        self.diagnostics = None

    def propose(self, delta: np.ndarray, *, force: bool = False) -> tuple:
        choice,ask = super().propose(delta,force=force)
        self.diagnostics = None
        b = self.belief
        if b is not None and not ask and self.rule.reserve:
            _,stats = self.pending
            # Pay for uncertainty in the fallback only if it is still plausible.
            p0 = stats[0][0]
            threshold = .20 if b.n>=12 else .10564977366685535
            if b.pi[0] >= 1.-self.rule.reserve and min(p0,1.-p0)>=threshold:
                ask = True
                self.pending = True,stats
        return choice,ask

    def select(self, contrasts: np.ndarray, seed: int) -> int:
        if self.pending is None or not self.pending[0] or self.belief is None:
            raise ValueError('No paid comparison available')
        if not self.rule.floor and not self.rule.disagreement:
            return super().select(contrasts,seed)
        b = self.belief
        x = contrasts / np.maximum(np.linalg.norm(contrasts,axis=1,keepdims=True),1.e-14)
        cold,mix,gap = acquisition(b,x)
        active = cold >= self.rule.floor*cold.max()
        objective = mix+self.rule.disagreement*gap*mix.max()
        j = int(np.argmax(np.where(active,objective,-np.inf)))
        self.pending = True,b.predict(unit(contrasts[j]))
        self.diagnostics = (cold[j],cold.max(),gap[j],float(j!=mix.argmax()))
        return j

    def settle(self, second: bool | None) -> float:
        before = self.w
        step = super().settle(second)
        if second is None:
            return step
        b = self.belief
        if self.rule.reset and b.pi[0]>=self.rule.reset:
            target = unit(b.m[0])
        elif self.rule.balance:
            target = unit(b.pi@b.m)
        else:
            return step
        self.stage = self.memory.preview(balanced(target) if self.rule.balance else target)
        self.w = self.stage.value
        return float(np.linalg.norm(self.w-before))
