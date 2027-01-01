"""Source-credit update with one online learner and a reverse six-vector at closure."""
from __future__ import annotations

import numpy as np

from mqr.studies.crossing42_compact import Compact
from mqr.studies.crossing42_student import probability, require
from mqr.studies.strait41_alias import UNIFORM
from mqr.studies.tide43_mixture import MODES, SHARE, Recall


def evidence(cards: list[np.ndarray]) -> np.ndarray:
    """Conditional likelihood of 0..8 signed replies for each of the six initial states."""
    require(len(cards)<=8,'lesson budget exceeded')
    v = np.ones(6)
    for z in reversed(cards):
        require(z.shape==(3,) and np.isfinite(z).all(),'invalid signed contrast')
        v = probability(z)*(.997*v+.0005*v.sum())
    return v


class Adjoint(Compact):
    """Defer source identification until closure. No shadow posteriors during action."""

    def __init__(self, mode: str='bank', direct: bool=False):
        require(mode in MODES,'unknown policy')
        super().__init__('bank',direct=direct)
        self.mode = mode
        self.credit = UNIFORM.copy()

    def begin(self, alias: str) -> None:
        require(self.active is None and isinstance(alias,str) and alias,'bad lesson')
        self.credit = (UNIFORM.copy() if self.mode=='fixed' else
                       (1.-SHARE)*self.credit+SHARE*UNIFORM)
        first = self.credit@Recall.options(self,alias)
        self.post = np.tile(first,2)*.5
        self.active = alias
        self.count = 0
        self.cards = []
        self.memory()
        self.verify()

    def update_credit(self) -> np.ndarray:
        """Pure prediction of end weights from the currently paid prefix, no state change."""
        require(self.active is not None,'no current lesson')
        v = evidence(self.cards)
        mass = self.credit*(Recall.options(self,self.active)@(.5*(v[:3]+v[3:])))
        return mass/mass.sum()

    def seal(self) -> None:
        require(self.active is not None and self.cards,'no feedback')
        # Read before append. The new record must not be used as its own prior.
        updated = self.update_credit()
        super().seal()
        self.credit = updated

    def memory(self) -> int:
        amount = super().memory()+self.credit.nbytes
        self.peak = max(self.peak,amount)
        return amount
