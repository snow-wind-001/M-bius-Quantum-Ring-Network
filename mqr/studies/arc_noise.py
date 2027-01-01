"""Interactive identification in the presence of at most one inconsistent action verdict."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

from mqr.studies.arc_certificate import Certified, select
from mqr.studies.arc_protocol import ALL, REPLY, tree


@lru_cache(None)
def cover(candidate: int, others: tuple) -> tuple:
    """A shortest list of probes disagreeing with every alternative at least once."""
    for n in range(1,9):
        for subset in combinations(range(8),n):
            if all(any(REPLY[i][q] != REPLY[candidate][q] for q in subset) for i in others):
                return subset
    raise ValueError('Indistinguishable rules')


class Resilient(Certified):
    """Retain <2 disagreements. No graph edge is admissible before a singleton."""

    def __init__(self, prior: int | None, check: bool = True):
        super().__init__(prior,check)
        self.clean = ALL

    @property
    def best(self) -> int:
        pool = self.clean or self.keep
        return next((i for i in pool if i//4 == self.prior), pool[0])

    def next_question(self) -> int:
        if self.pending is not None:
            raise ValueError('Pending verdict')
        if len(self.keep) == 1:
            return -1
        if len(self.clean) == 1:
            return cover(self.best, tuple(i for i in self.keep if i != self.best))[0]
        pool = self.clean or self.keep
        if self.best//4 != self.prior:
            return tree(pool)[1]
        if self.steps < 2:
            return self.steps
        return select(pool, self.best)

    def grade(self, correct: bool) -> None:
        if self.pending is None or type(correct) is not bool:
            raise ValueError('Expected one verdict')
        q, bit = self.pending
        matched = tuple(i for i in self.keep if (REPLY[i][q] == bit) == correct)
        retained = tuple(i for i in self.keep if i in matched or i in self.clean)
        if not retained:
            raise ValueError('与多条已确认判词矛盾')
        self.clean = tuple(i for i in self.clean if i in matched)
        self.keep, self.pending = retained, None
        self.steps += 1


class Grid(Resilient):
    """One receipt per cell. Use old knowledge to order probes and predict, never waive checks."""

    def __init__(self, prior: int | None, check: bool = True):
        super().__init__(prior,check)
        self.asked = ()

    def next_question(self) -> int:
        if self.pending is not None:
            raise ValueError('Pending verdict')
        if len(self.keep) == 1:
            return -1
        if len(self.asked) == 8:
            if len(self.keep) != 2:
                raise ValueError('Invalid one-error ambiguity')
            return tree(self.keep)[1]
        if self.steps >= 9:
            raise ValueError('Too many probes')
        pool = self.clean or self.keep
        remaining = [q for q in range(8) if q not in self.asked]
        if len(pool) == 1:
            return remaining[0]
        proposed = select(pool, self.best) if self.best//4 == self.prior else tree(pool)[1]
        return proposed if proposed in remaining else remaining[0]

    def grade(self, correct: bool) -> None:
        q = self.pending[0] if self.pending is not None else None
        super().grade(correct)
        self.asked += (q,)
