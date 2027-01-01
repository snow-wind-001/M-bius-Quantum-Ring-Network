"""Soft auxiliary memory can inform new hypotheses without editing stored responses."""
from __future__ import annotations

import numpy as np

from mqr.studies.shoal_agent import Memory, Revisable
from mqr.studies.lagoon_agent import EYE, choice


class Hints:
    """Per-role ridge with eight soft outputs and replacement of recurring observations."""

    def __init__(self):
        self.basis = Memory()
        self.targets = np.empty((0,8))
        self.factors = np.empty((0,8))

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = (self.basis.keys @ x) @ self.factors
        p = np.exp(20.*(z-z.max()))
        return .98*p/p.sum()+.02/8

    def teach(self, x: np.ndarray, prob: np.ndarray) -> None:
        i = self.basis.find(x)
        if i is None:
            # Only the inverse Gram factor is used. No hard target is read for inference.
            self.basis.commit(self.basis.prepare(x,0))
            self.targets = np.vstack([self.targets,prob])
        else:
            self.targets[i] = prob
        self.factors = self.basis.inverse @ self.targets

    def size(self) -> int:
        return self.basis.size()+self.targets.nbytes+self.factors.nbytes


def marginals(posterior: np.ndarray, prior: np.ndarray) -> list[np.ndarray]:
    """Normalized per-episode likelihood under a uniform reference over the 512 triples."""
    if np.any(prior <= 0.) or posterior.shape!=(8,8,8) or prior.shape!=posterior.shape:
        raise ValueError("Invalid prior")
    lik = posterior / prior
    lik /= lik.sum()
    return [lik.sum(axis=axes) for axes in ((1,2),(0,2),(0,1))]


class Pilot(Revisable):
    """One-game lessons. Unconfirmed information is never used by stored()."""

    def __init__(self, mode: str = 'soft'):
        if mode not in ('soft','hard','permute','off','late'):
            raise ValueError('Unknown pilot')
        super().__init__()
        self.mode = mode
        self.hints = [Hints() for _ in range(3)] if mode!='off' else []
        self.traces = None
        self.prior = None

    def begin(self, x: np.ndarray) -> None:
        super().begin(x)
        if self.hints:
            pieces = [self.mass.sum(axis=ax) for ax in ((1,2),(0,2),(0,1))]
            for i,(m,h,row) in enumerate(zip(self.channels,self.hints,x)):
                if m.find(row) is None and len(h.targets):
                    pieces[i] = .15 * pieces[i] + .85 * h.predict(row)
            a,b,c = pieces
            self.mass = a[:,None,None]*b[None,:,None]*c[None,None,:]
            self.q = choice(self.mass)
        self.prior = self.mass.copy()
        self.traces = None

    def _promote(self) -> None:
        self.traces = marginals(self.mass,self.prior)
        super()._promote()

    def finish(self) -> None:
        if not self.settled and self.n:
            self.traces = marginals(self.mass,self.prior)
        super().finish()
        if self.traces is not None:
            for i,(h,row,prob) in enumerate(zip(self.hints,self.active,self.traces)):
                if self.mode=='hard':
                    prob = EYE[int(prob.argmax())]
                elif self.mode=='permute':
                    prob = np.roll(prob, i+1)
                h.teach(row,prob)
            self.traces = None

    def size(self) -> int:
        return super().size()+sum(h.size() for h in self.hints)

