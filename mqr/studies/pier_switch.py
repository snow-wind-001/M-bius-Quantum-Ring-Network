"""Temporary control rights for the no-reuse explanation, while every explanation still learns."""
from __future__ import annotations

import numpy as np

from mqr.studies.loom_filter import unit
from mqr.studies.pier_student import Pier, Policy
from mqr.studies.prism_model import THRESHOLD


class Relay(Pier):
    """Delegate decisions using only evidence available before the current question."""

    def __init__(self, channels, addresses: dict, method: str = 'relay'):
        if method not in ('relay','act','ask'):
            raise ValueError('Unsupported controller')
        super().__init__(channels,addresses,'spread',config=Policy())
        self.method = method

    def fallback(self) -> bool:
        return self.belief is not None and bool(self.belief.pi[0]>=1./3.)

    def propose(self, delta: np.ndarray, *, force: bool = False) -> tuple:
        choice,ask = super().propose(delta,force=force)
        if self.method!='act' and self.fallback():
            _,stats = self.pending
            p = stats[0][0]
            cut = .20 if self.belief.n>=12 else THRESHOLD
            ask = bool(force or self.turn<4 or min(p,1.-p)>=cut)
            self.pending = ask,stats
        return choice,ask

    def select(self, contrasts: np.ndarray, seed: int) -> int:
        if self.method=='act' or not self.fallback():
            return super().select(contrasts,seed)
        saved = self.belief.pi
        try:
            self.belief.pi = np.zeros_like(saved)
            self.belief.pi[0] = 1.
            return super().select(contrasts,seed)
        finally:
            self.belief.pi = saved

    def settle(self, second: bool | None) -> float:
        previous = self.w
        step = super().settle(second)
        if second is not None and self.method!='ask' and self.fallback():
            self.stage = self.memory.preview(unit(self.belief.m[0]))
            self.w = self.stage.value
            return float(np.linalg.norm(self.w-previous))
        return step
