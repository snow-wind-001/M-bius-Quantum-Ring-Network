"""Select post-move binary feedback by the excess depth of the resulting code tree."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoyant_agent import bits
from mqr.studies.dune_agent import H, single
from mqr.studies.reef_guided import length
from mqr.studies.reef_stream import Stream

ARMS = ('depth', 'late_depth', 'passive', 'late_passive', 'queue', 'fresh', 'frozen', 'risk')


def excess(mask: int, one: int, action: int, prior: np.ndarray) -> tuple[float, float]:
    """Return excess code length and expected error for a nontrivial split of a 32-bit mask."""
    if not (0 < one < mask and one & mask == one and action in (0, 1)):
        raise ValueError('Require two nonempty sides and a committed binary action')
    sides = [[float(prior[k]) for k in bits(side)] for side in (mask ^ one, one)]
    total = sides[0]+sides[1]
    mass = sum(total)
    if not np.isfinite(mass) or min(total) <= 0:
        raise ValueError('Need a positive prior on each feasible hypothesis')
    g = 1+(length(sides[0])+length(sides[1])-length(total))/mass
    return g, sum(sides[1-action])/mass


class Pupil(Stream):
    """Upgrade passive review. Keep the same on-board decisions and singleton-only supervision."""

    def __init__(self, arm: str = 'depth'):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(arm if arm in ('queue', 'frozen') else 'stream')
        self.arm30 = arm.removeprefix('late_')
        self.receipts = []  # Evaluation only, deliberately not persisted into the next lesson.

    def offer(self, pair: tuple) -> tuple[int, bool]:
        action, buy = super().offer(pair)
        if self.arm30 == 'passive':
            return action, buy
        one = self.pending[0]
        if one and one != self.mask:
            if self.arm30 == 'risk' and self.paid and self.guess.confidence >= .99:
                buy = False
                self.count['paused'] += 1
            elif self.turn > 24:
                buy = True
            elif single(self.mask, H) is None or not self.audit[-1][1]:
                gap, error = excess(self.mask, one, action, self.prior)
                buy = gap <= error + (.04 if self.turn <= 12 else .40) + 1e-12
                self.count['evaluated'] += 1
        self.pending = (one, action, buy)
        return action, buy

    def settle(self, ok: bool | None) -> None:
        prior = self.pending
        super().settle(ok)
        if ok is not None:
            self.receipts.append((self.turn, prior[0], prior[1], int(ok)))
