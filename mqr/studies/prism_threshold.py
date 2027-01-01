"""A paid-evidence admission rule for observable changes of text with hidden changes of law."""
from __future__ import annotations

import numpy as np

from mqr.studies.prism_model import Evidence, unit, THRESHOLD

RULES = ('guarded', 'mild', 'public10', 'matched', 'queue')


class Guarded(Evidence):
    """A shadow learner can control both asking and action only after adequate evidence."""

    def __init__(self, channels, rule: str = 'guarded'):
        if rule not in RULES:
            raise ValueError('Unknown rule')
        super().__init__(channels, {'public10':'public', 'matched':'matched',
                                    'queue':'queue'}.get(rule,'evidence'))
        self.factor = 3. if rule=='mild' else 10.
        self.admissions = 0
        self.removals = 0

    def _entry(self) -> float:
        return .5

    @property
    def active(self) -> bool:
        return self.live is not None and self.weight >= self.factor*self.posterior[0]

    @property
    def w(self) -> np.ndarray:
        if self.live is not None and not self.active:
            return unit(self.live[0].m)
        return super().w

    def propose(self, key: tuple, delta: np.ndarray, selected: bool | None = None,
                *, request: bool = False) -> tuple:
        choice, ask, uncertainty = super().propose(key,delta,selected,request=request)
        if self.live is not None and not self.active and self.mode!='matched':
            _, x, _, p = self.pending
            uncertainty = min(p[0],1.-p[0])
            ask = bool(self.turn<4 or uncertainty>=THRESHOLD or request)
            self.pending = choice,x,ask,p
        return choice,ask,uncertainty

    def settle(self, correct: bool | None) -> float:
        before = self.active
        step = super().settle(correct)
        self.admissions += int(not before and self.active)
        self.removals += int(before and not self.active)
        return step
