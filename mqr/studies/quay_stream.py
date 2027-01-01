"""Carry only the probability of transferability, never the sign or the lesson identifier."""
from __future__ import annotations

import numpy as np

from mqr.studies.quay_student import Student, Belief

MODES = ('carry','uniform','split','coupled','cold')


def group_ids(belief: Belief) -> np.ndarray:
    return (belief.signs!=0) @ np.array([1,2])


class Stream(Student):
    """Preserve the committed 6-bit responses and update a four-state predictive distribution."""

    def __init__(self, channels, addresses: dict, policy: str = 'carry'):
        if policy not in MODES:
            raise ValueError(policy)
        super().__init__(channels,addresses,'jointpack' if policy=='coupled' else 'packed')
        self.policy = policy
        self.prior = np.full(4,.25)

    def pooled(self) -> np.ndarray:
        if self.belief is None:
            raise ValueError('Only a training lesson has probabilities')
        return np.bincount(group_ids(self.belief),weights=self.belief.pi,minlength=4)

    def seal(self) -> None:
        if self.pending is not None:
            raise ValueError('Pending comparison')
        post = self.pooled() if self.policy=='carry' and self.stage is not None else None
        super().seal()
        if post is not None:
            self.prior = .72*post+.28/4

    def listen(self, key: tuple) -> bool:
        unchanged = self.key==key
        fresh = super().listen(key)
        if fresh and not unchanged:
            if self.policy=='cold':
                self.belief.pi[:] = 0.
                self.belief.pi[0] = 1.
            elif self.policy in ('carry','uniform'):
                ids = group_ids(self.belief)
                self.belief.pi = self.prior[ids] / np.bincount(ids)[ids]
        return fresh
