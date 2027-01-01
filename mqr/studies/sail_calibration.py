"""Short optional calibration games, isolated from the learner's live board."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, tanh

import numpy as np

from analysis.sail_theory import MASKS, PAIR, opening, probe
from mqr.go import GoBoard
from mqr.studies.keel_agent import Delay

VOTES = np.array([[(probe(m)>>h)&1 for h in range(16)] for m in range(8)],dtype=float)


def belief(logit: float, side: np.ndarray | None, lag: np.ndarray | None) -> np.ndarray:
    """Rank-one factor prior, mixing in uncertainty at the start of each request."""
    near = 1./(1.+exp(-3.*tanh(.5*logit)))
    d = np.array([near,1.-near]) if side is None else .98*side+.01
    l = np.full(8,.125) if lag is None else .98*lag+.02/8
    return np.outer(l,d).ravel()


@dataclass
class Calibration:
    """Takes a [16] prior on 2*lag+direction, never sees the teacher's rule."""
    q: np.ndarray
    minimum: int = 1
    bits: list = field(default_factory=list)
    pending: tuple | None = None

    def __post_init__(self):
        self.q = np.array(self.q, dtype=float, copy=True)
        if (self.q.shape!=(16,) or not np.isfinite(self.q).all() or self.q.min()<0
                or abs(self.q.sum()-1.)>1.e-8 or self.minimum not in (0,1,7)):
            raise ValueError('Invalid prior or minimum')

    @property
    def ready(self) -> bool:
        return len(self.bits)==7 or (len(self.bits)>=self.minimum and bool(self.q.max()>=.92))

    def ask(self, mask: int | None = None) -> tuple:
        if self.pending is not None or self.ready:
            raise ValueError('No new probe needed')
        if mask is None:
            gap = np.abs(VOTES @ self.q-.5)
            mask = min(MASKS,key=lambda m:(round(float(gap[m]),12),MASKS.index(m)))
        history = opening(mask)
        board,ring = GoBoard(10),Delay(8)
        for p in history:
            board.play(p)
            ring.push(p)
        seen,picks = ring.features(PAIR)
        if seen!=65535 or any((picks>>i)&1 != VOTES[mask,i] for i in range(16)):
            raise ArithmeticError('Opening was inconsistent')
        choice = int(VOTES[mask] @ self.q > .5+1.e-12)
        self.pending = mask,choice
        board.play(PAIR[choice])
        return history,choice

    def settle(self, correct: bool) -> None:
        if type(correct) is not bool or self.pending is None:
            raise ValueError('One Boolean required per move')
        mask,choice = self.pending
        self.pending = None
        y = choice^int(not correct)
        self.bits.append(y)
        self.q *= np.where(VOTES[mask]==y,.94,.06)
        self.q /= self.q.sum()

    def install(self, student, item: tuple[str,str]) -> int:
        """Install soft evidence, preserving archived behavior. No historical moves are imported."""
        if not self.ready or self.pending is not None or student.pending is not None:
            raise ValueError('Unresolved action')
        student.accept(item,self.q.reshape(8,2))
        return int(self.q.argmax())

