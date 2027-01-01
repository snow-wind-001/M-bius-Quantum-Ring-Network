"""Use previous skills only to choose among minimum-depth decision trees."""
from __future__ import annotations

from functools import lru_cache
from mqr.studies.arc_protocol import Lesson, REPLY, tree


@lru_cache(None)
def select(keep: tuple, predicted: int) -> int:
    """Minimize the surviving set on the predicted branch, subject to uniform optimality."""
    optimal = tree(keep)[0]
    choices = []
    for q in range(8):
        same = tuple(i for i in keep if REPLY[i][q] == REPLY[predicted][q])
        if len(same) < len(keep):
            diff = tuple(i for i in keep if i not in same)
            if len(keep) + tree(same)[0] + tree(diff)[0] == optimal:
                choices.append((len(same), q))
    return min(choices)[1]


class Certified(Lesson):
    """Stop only at a singleton. The prior changes testing order, never admissibility."""

    def next_question(self) -> int:
        if self.pending is not None:
            raise ValueError('Pending verdict')
        if len(self.keep) <= 1 or self.best//4 != self.prior:
            return tree(self.keep)[1]
        if self.steps < 2:
            return self.steps
        return select(self.keep, self.best)


class PredictionOnly(Certified):
    """Allow the old program to steer actions but not the questions."""

    def next_question(self) -> int:
        if self.pending is not None:
            raise ValueError('Pending verdict')
        return tree(self.keep)[1]
