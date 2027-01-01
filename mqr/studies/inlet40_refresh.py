"""Separate accumulated inquiry precision and contractive transfer for fitting."""
from __future__ import annotations

import numpy as np

from mqr.studies.inlet40_change import Change, D, RIDGE, givens, require, unit


class Patrol(Change):
    """One precommitted opportunity per course guarantees a real response when available."""

    def __init__(self,policy: str,direct: bool=False):
        require(policy in ('watch','recent'),'policy')
        super().__init__('bank',direct)
        self.policy = policy
        self.inquiry = self.r.copy()

    def memory(self) -> int:
        size = super().memory()+self.inquiry.nbytes
        self.peak = max(self.peak,size)
        return size

    def begin(self,key: tuple,occasion: int) -> None:
        require(0<=occasion<16,'occasion')
        super().begin(key)
        self.occasion = occasion
        self.position = 0
        self.forced = False
        if self.policy=='recent' and self.keys:
            h = self.r if self.direct else self.r.T@self.r
            h = .75*h+.25*RIDGE*np.eye(D)
            self.r = h if self.direct else np.linalg.cholesky(h).T
            self.b = h@self.w

    def choose(self,x: np.ndarray,review: tuple | None=None) -> tuple:
        """Keep the action fixed on an extra purchase, before seeing the label."""
        if review is not None:
            return super().choose(x,review)
        fit = self.r
        try:
            self.r = self.inquiry
            pair,action,buy,gain = super().choose(x)
        finally:
            self.r = fit
        if self.position==self.occasion and not buy:
            buy = self.forced = True
        self.position += 1
        return pair,action,buy,gain

    def update(self,d: np.ndarray,answer: int) -> list:
        info = super().update(d,answer)
        z = (2*answer-1)*unit(d)
        if self.direct:
            self.inquiry += np.outer(z,z)
        else:
            givens(self.inquiry,z)
        return info
