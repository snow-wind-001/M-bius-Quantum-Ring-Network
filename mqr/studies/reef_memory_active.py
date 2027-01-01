"""Split confidence for proposing a move and for terminating a sequence of purchases."""

from __future__ import annotations

import numpy as np

from mqr.studies.reef_memory import Student, MUL

ARMS = ('split', 'independent', 'strong', 'fixed', 'queue')


class Guarded(Student):
    """All decisions use current readout, purchased likelihood and old calibration only."""

    def __init__(self, role: str):
        if role not in ARMS:
            raise ValueError('Unknown student')
        super().__init__(transfer=role in ('split', 'queue', 'strong'))
        self.role = role
        self.start = 0

    def begin(self, frame: int) -> None:
        super().begin(frame)
        self.start = self.paid

    def program(self) -> int:
        """Use a weak prior for decisions but preserve the strong one for charging."""
        if self.active is None:
            raise ValueError('Closed lesson')
        if self.bank[self.active] != 255 or self.role not in ('split', 'queue'):
            return super().program()
        weak = .125 * self.shared + .875 / 8
        return MUL[self.active][int((weak * self.likelihood).argmax())]

    def verified(self) -> bool:
        """Check the same program under both priors and under current data alone."""
        if self.active is None or self.paid - self.start < 2:
            return False
        i = MUL[self.active].index(self.program())
        p = self.prior * self.likelihood
        return bool(p[i] >= .99 * p.sum() and self.likelihood[i] >= .95 * self.likelihood.sum())

    def offer(self, prob: np.ndarray, pair: np.ndarray) -> tuple[int, bool]:
        action, buy = super().offer(prob, pair)
        if self.role != 'fixed' and buy and (prob.max() - prob.min() < 1e-12 or self.verified()):
            self.pending = (action, False, self.pending[2])
            return action, False
        return action, buy

