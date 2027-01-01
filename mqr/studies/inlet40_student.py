"""E40 course-local stopping on an E39 protected online learner."""
from __future__ import annotations

import numpy as np

from mqr.studies.inlet40_features import CAP, MIN_PAID, describe
from mqr.studies.sound39_student import Pupil, require

ARMS = ('bank','solo','keep','reset','cap')
# Public historic teaching only. Reproduce with analysis.inlet40_fit.
WEIGHTS = np.array([
    -.000069208574, -.000392838416, -.027661614710, .097014248063,
    .035133649305, -.048749092895, .343668175958, .456261201796,
    -.095491367792, .683288349796, -.098916478012, -.199210648160,
])
WEIGHTS.setflags(write=False)
BIAS = -.010317388319
THRESHOLD = .081586008652


class Learner(Pupil):
    """Propose the original action even when suppressing this and all later lesson bills."""

    def __init__(self, policy: str='bank', direct: bool=False):
        require(policy in ARMS, 'unknown stopping policy')
        self.policy = policy
        super().__init__('solo' if policy in ('solo','reset') else 'bank',direct)
        self._reset_stop()

    def _reset_stop(self) -> None:
        self.stopped_at = None
        self.would_stop_at = None
        self.opportunities = 0
        self.stop_estimate = None

    def begin(self, key: tuple) -> None:
        super().begin(key)
        self._reset_stop()

    def choose(self, x: np.ndarray, pts: list, review: tuple | None=None) -> tuple:
        """Consume a public [16,6] menu, emitting the original pair, action, bill and risk."""
        ij,act,buy,gain = super().choose(x,pts,review)
        if review is not None:
            return ij,act,buy,gain
        index = self.opportunities
        self.opportunities += 1
        if buy and self.stopped_at is None:
            if self.policy=='cap':
                if len(self.cards)>=CAP:
                    self.stopped_at = index
            elif len(self.cards)>=MIN_PAID and self.would_stop_at is None:
                v,_,_ = describe(self,x,ij,gain)
                score = round(float(v@WEIGHTS+BIAS),12)
                if score<=THRESHOLD:
                    self.would_stop_at = index
                    self.stop_estimate = score
                    if self.policy in ('bank','solo'):
                        self.stopped_at = index
        return ij,act,buy and self.stopped_at is None,gain

    def update(self, delta: np.ndarray, bit: int) -> list:
        """Accept a real receipt, including a shared receipt on a nonacting shadow."""
        require(self.stopped_at is None,'teaching already stopped')
        return super().update(delta,bit)
