"""E43. Match the E42 tally baseline, including its tie convention, on live menus."""
from __future__ import annotations

import numpy as np

from mqr.studies.crossing42_compact import Compact
from mqr.studies.crossing42_student import Student, require


class Votes(Student):
    """One [3] tally per name. Predict with the uniform mixture over the best hypotheses."""

    def __init__(self):
        super().__init__('solo', direct=True)
        self.tie = None

    def winners(self) -> np.ndarray:
        scores = self.counts + np.tile(self.shared[self.active], 2)
        best = scores == scores.max()
        return best / best.sum()

    def begin(self, alias: str) -> None:
        require(self.active is None and isinstance(alias,str) and alias,'invalid start')
        self.active = alias
        self.shared.setdefault(alias,np.zeros(3,dtype=np.int64))
        self.cards = []
        self.count = 0
        self.counts = np.zeros(6,dtype=np.int64)
        self.post = self.winners()
        self.memory()
        self.verify()

    def choose(self, x: np.ndarray, pts: list, review: int | None=None) -> tuple:
        """Record only the public tie break before a purchased answer."""
        require(self.tie is None,'pending vote')
        ij,act,buy,info = super().choose(x,pts,review)
        if buy:
            self.tie = int(pts[ij[1]]<pts[ij[0]])
        return ij,act,buy,info

    def update(self, delta: np.ndarray, answer: int) -> list:
        require(self.active is not None and self.tie is not None and len(self.cards)<8
                and delta.shape==(3,) and np.isfinite(delta).all()
                and type(answer) is int and answer in (0,1),'invalid answer')
        before = self.post
        gap = np.r_[delta,-delta]
        self.counts += np.where(np.abs(gap)<=1.e-12,self.tie,gap>0.)==answer
        self.tie = None
        self.post = self.winners()
        self.cards.append((2*answer-1)*delta)
        self.memory()
        self.verify()
        return [float(np.linalg.norm(self.post-before)),1.,0]

    def seal(self) -> None:
        require(self.active is not None and self.cards and self.tie is None,'unfinished lesson')
        self.shared[self.active] += np.maximum(self.counts[:3],self.counts[3:])
        super().seal()
        del self.counts

    def recall(self, idx: int, method: str='fixed') -> np.ndarray:
        p = self.read(idx)
        return p[:3]-p[3:6]

    def verify(self) -> None:
        for i in range(len(self.aliases)):
            row = self.read(i)
            if row[9]>1.e-9:
                ratio = float(self.recall(i)@row[6:9]/row[9])
                require(abs(ratio-1.)<1.e-9,'changed archive')
                self.minimum = min(self.minimum,ratio)
                self.checked += 1

    def memory(self) -> int:
        amount = super().memory()
        if self.active is not None:
            amount += self.counts.nbytes
        self.peak = max(self.peak,amount)
        return amount


def learner(name: str) -> Student:
    """All policies receive the same public menu and answer interface."""
    if name=='vote':
        return Votes()
    if name=='direct':
        return Compact('bank',direct=True)
    require(name in ('bank','solo'),'unknown student')
    return Compact(name)
