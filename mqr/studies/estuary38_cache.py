"""Keep a private local prediction on rejection without assigning a new shared distribution."""
from __future__ import annotations

import numpy as np

from mqr.studies.cove_student import BASIS,Q
from mqr.studies.estuary38_council import Council,Student
from mqr.studies.estuary38_student import require


class LocalCouncil(Council):
    """Three-number local readouts, sealed in six-phase blocks outside the transfer mechanism."""

    def __init__(self,trained: Student):
        self.local = []
        self.index = {}
        super().__init__(trained)

    def memory(self) -> int:
        size = super().memory()+sum(b.nbytes for b in self.local)
        self.peak = max(self.peak,size)
        return size

    def seal(self) -> dict:
        key = self.key
        w = self.mean()
        require(np.isfinite(w).all(),'invalid local mean')
        status = super().seal()
        if status['choice']=='freeze':
            i,j = divmod(len(self.index),6)
            if j==0:
                self.local.append(np.zeros((6,3)))
            self.local[i] = Q @ self.local[i]+np.outer(BASIS[0],w)
            self.index[key] = (i,j)
        self.memory()
        return status

    def recall(self,key: tuple) -> np.ndarray:
        if key not in self.index:
            return super().recall(key)
        i,j = self.index[key]
        age = min(6,len(self.index)-6*i)-j-1
        return BASIS[age] @ self.local[i]
