"""Anytime fixed-key audit on complete lag x direction rows, without a board selector."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

from mqr.studies.keel_agent import ALL, CLOSE

# Conditional probability of a wrong paid answer must be at most 6%.
RATIO = Fraction(3, 47)
ALPHA = Fraction(1, 100)


@lru_cache(maxsize=256)
def thresholds(hint: int | None, alpha: Fraction = ALPHA) -> tuple[int, ...]:
    """One static episode. The hint may be stale but must precede receipt one."""
    if hint is not None and (type(hint) is not int or not 0 <= hint < 16):
        raise ValueError('Bad prior hypothesis')
    if not 0 < alpha < 1:
        raise ValueError('Need an error allowance strictly between zero and one')
    r = 1
    while 15*RATIO**r > alpha:
        r += 1
    special = 1
    while RATIO**special + 14*RATIO**r > alpha:
        special += 1
    return tuple(special if k == hint else r for k in range(16))


def family_bound(levels: tuple[int, ...]) -> Fraction:
    """Largest first-crossing union bound over all possible true rules."""
    if len(levels) != 16 or any(type(t) is not int or t < 1 for t in levels):
        raise ValueError('Expected 16 positive integer levels')
    mass = [RATIO**r for r in levels]
    return sum(mass)-min(mass)


class Certificate:
    """One episode, one fixed key. Consume (seen,picks) from a width-eight ring."""

    def __init__(self, hint: int | None = None, alpha: Fraction = ALPHA):
        self.levels = thresholds(hint, alpha)
        self.hint = hint
        self.live = tuple(range(16))
        self.scores = [0]*16
        self.paid = self.calls = 0
        self.pending = None
        self.stopped_at = None

    @property
    def answer(self) -> int | None:
        return self.live[0] if len(self.live) == 1 else None

    def offer(self, features: tuple[int, int]) -> tuple[int, bool]:
        """Return the action index and a purchase commitment before seeing feedback."""
        if self.pending is not None:
            raise ValueError('Settle the prior commitment first')
        seen, picks = features
        if (seen != ALL or type(picks) is not int or not 0 <= picks <= ALL
                or (picks ^ (picks >> 1)) & CLOSE != CLOSE):
            raise ValueError('Need complete, complementary binary predictions')
        leader = max(self.live, key=lambda j: (self.scores[j], j == self.hint))
        action = (picks >> leader) & 1
        buy = any(((picks >> j) & 1) != action for j in self.live)
        self.pending = picks, action, buy
        return action, buy

    def settle(self, correct: bool | None) -> int | None:
        """Only paid Boolean verdicts update evidence. Stops are absorbing."""
        if self.pending is None:
            raise ValueError('Commit to an action first')
        picks, action, buy = self.pending
        if (buy and type(correct) is not bool) or (not buy and correct is not None):
            raise ValueError('Mismatched receipt')
        self.pending = None
        self.calls += 1
        if buy:
            self.paid += 1
            label = action ^ int(not correct)
            for k in self.live:
                self.scores[k] += int(((picks >> k) & 1) == label)
            # Always keep the score leader. Exited rules cannot remove survivors.
            cutoff = max(self.scores[k]-self.levels[k] for k in self.live)
            self.live = tuple(j for j in self.live if self.scores[j] > cutoff)
            if len(self.live) == 1:
                self.stopped_at = self.calls
        return self.answer
