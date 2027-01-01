"""E36B. Compare the old interpretation and an independent explanation."""
from __future__ import annotations

import numpy as np

from mqr.studies.cove_student import Lane, Lesson, Student, FORMS, UNIFORM, WIDTH, votes, normalize


def survival(lane: Lane, restart: float = .12) -> np.ndarray:
    """Filter the marginal evidence of past lessons, allowing unannounced changes."""
    if not 0 <= restart <= 1:
        raise ValueError('Invalid restart probability')
    pi = UNIFORM
    for j in range(lane.n):
        e = np.round(lane.read(j)[-FORMS:], 9)
        p = normalize(pi * np.exp(e - e.max()))
        pi = (1 - restart)*p + restart*UNIFORM
    return pi


class Changing(Student):
    """Use the same protected memory with one optional counterexample per active lesson."""

    def __init__(self, audit: bool):
        super().__init__()
        self.audit = audit
        self.checked = self.extra = False

    def begin(self, key: tuple, axis: int, lag: int) -> Lesson:
        old = super().begin(key, axis, lag)
        self.checked = self.extra = False
        if axis not in self.lanes:
            return old
        updated = Lesson(axis, lag, survival(self.lanes[axis]), old.active)
        self.current = (key, axis, updated)
        return updated

    def needs_panel(self) -> bool:
        if not self.audit or self.current is None or self.checked:
            return False
        lesson = self.current[2]
        return lesson.active and lesson.n >= 2

    def challenge(self, panel: np.ndarray, expected: bool) -> int | None:
        """A selected challenge must still be paid for before use."""
        if not self.needs_panel():
            return None
        lesson = self.current[2]
        pi = normalize(np.exp(lesson.evidence - lesson.evidence.max()))
        w = (pi[:, None, None] * lesson.conditional).ravel()
        h = votes(panel, lesson.axis).reshape(len(panel), WIDTH)
        gap = np.round(abs(h @ (w - lesson.w)), 10)
        if gap.max() < .28:
            return None
        self.checked = True
        self.extra = not expected
        return int(np.argmax(gap))
