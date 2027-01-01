"""E43C. A two-answer minimum for disambiguation and a hard budget of four."""
from __future__ import annotations

import numpy as np

from mqr.studies.crossing42_compact import Compact
from mqr.studies.crossing42_student import L, R, gain, require
from mqr.studies.tide43_adjoint import Adjoint
from mqr.studies.tide43_mixture import Recall


class Short:
    """Leave all posterior operations and anchor checks to the original learner."""

    def choose(self, x: np.ndarray, pts: list, review: int | None=None) -> tuple:
        if review is not None:
            return super().choose(x,pts,review)
        require(x.shape==(16,3) and np.isfinite(x).all() and len(set(pts))==16,'bad menu')
        require(self.active is not None and self.count<16,'not in a lesson')
        scores = gain(x[R]-x[L],self.post)
        k = int(np.argmax(scores.round(10)))
        value = float(scores[k])
        n = len(self.cards)
        buy = n<2 or (n<4 and round(float(self.post.max()),12)<.80)
        self.count += 1
        if not buy:
            k = 0
        a,b = int(L[k]),int(R[k])
        gap = float((x[b]-x[a])@self.p)
        bit = int(gap>1.e-12 or (abs(gap)<=1.e-12 and pts[b]<pts[a]))
        return [a,b],bit,buy,value


class ShortRecall(Short, Adjoint):
    """Defer source selection until closure."""


class Parallel(Short, Recall):
    """Same query, ordinary address table and three explicitly running sources."""


class Reset(Short, Compact):
    """No sharing across lessons."""


def actor(mode: str, direct: bool=False) -> Compact:
    if mode=='solo':
        return Reset('solo',direct=direct)
    require(mode in ('shift','stable'),'unknown student')
    return Parallel(direct=True) if direct else ShortRecall()
