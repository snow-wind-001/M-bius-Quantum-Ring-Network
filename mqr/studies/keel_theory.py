"""Prequential sign audit on opportunities where two candidate actions disagree."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import comb, inf, nextafter


def _upper(num: int, den: int) -> float:
    """Round an exact, nonnegative probability up, including tiny nonzero tails."""
    value = num / den
    a, b = value.as_integer_ratio()
    return nextafter(value, inf) if a*den < num*b else value


def majority_error(window: int, error: float) -> float:
    """Binomial upper tail for an odd window and conditional error at most error."""
    if type(window) is not int or window < 1 or window % 2 != 1 or not 0 <= error < .5:
        raise ValueError('Odd positive window and error in [0, .5) required')
    if error == 0:
        return 0.
    # Numerators of successive masses share denominator d**window. This avoids
    # underflow before multiplying by a large binomial coefficient.
    a, d = error.as_integer_ratio()
    i = window//2+1
    term = comb(window,i)*a**i*(d-a)**(window-i)
    total = term
    for k in range(i+1,window+1):
        term = term*(window-k+1)*a//(k*(d-a))
        total += term
    return _upper(total,d**window)


@dataclass(frozen=True)
class Reserve:
    """Buy exactly window times per span opportunities. Costs exclude common actions."""
    span: int
    window: int

    def __post_init__(self) -> None:
        if (type(self.span) is not int or type(self.window) is not int
                or not 1 <= self.window <= self.span or self.window % 2 != 1):
            raise ValueError('Expected an odd window no larger than span')

    def cap(self, opportunities: int) -> int:
        if type(opportunities) is not int or opportunities < 0:
            raise ValueError('Nonnegative integer horizon required')
        return (opportunities*self.window+self.span-1)//self.span

    def bounds(self, horizon: int, error: float) -> tuple[float, float]:
        """Stable-world familywise false alarm and fixed-point missed flip bounds."""
        if horizon < self.span:
            raise ValueError('A complete deadline interval must fit')
        tail = majority_error(self.window, error)
        a, d = tail.as_integer_ratio()
        return _upper(min(d,(self.cap(horizon)-self.window+1)*a),d), tail


def plan(horizon: int, deadline: int, error: float, false_alarm: float,
         miss: float) -> Reserve | None:
    """Cheapest guaranteed odd window within this rolling-majority policy family."""
    if not (type(horizon) is int and type(deadline) is int and 1 <= deadline <= horizon
            and 0 <= false_alarm <= 1 and 0 <= miss <= 1 and 0 <= error < .5):
        raise ValueError('Invalid deadline, horizon or probability')
    if error > 0 and min(false_alarm,miss) == 0:
        return None
    for m in range(1, deadline+1, 2):
        reserve = Reserve(deadline, m)
        a, b = reserve.bounds(horizon, error)
        if a <= false_alarm and b <= miss:
            return reserve
    return None


class SignAudit:
    """A public choice precedes each private verdict. Corrections affect later turns only.

    The caller provides an initial phase uniformly sampled in range(reserve.span)
    when using the fixed-start expectation guarantee. +1 denotes the old rule.
    """
    def __init__(self, reserve: Reserve, phase: int):
        if type(phase) is not int or not 0 <= phase < reserve.span:
            raise ValueError('Invalid phase')
        self.reserve = reserve
        self.phase = phase
        self.side = 1
        self.paid = 0
        self.opportunities = 0
        self.pending = False
        self._votes: deque[int] = deque(maxlen=reserve.window)
        self._sum = 0

    def offer(self, disagree: bool) -> tuple[int, bool]:
        """Return current orientation and whether a real verdict must be bought."""
        if self.pending or type(disagree) is not bool:
            raise ValueError('Missing settlement or invalid opportunity')
        if disagree:
            self.opportunities += 1
            self.phase += self.reserve.window
            if self.phase >= self.reserve.span:
                self.phase -= self.reserve.span
                self.pending = True
        return self.side, self.pending

    def settle(self, correct: bool) -> None:
        """Interpret the verdict relative to the action actually submitted."""
        if not self.pending or type(correct) is not bool:
            raise ValueError('One Boolean per purchased action required')
        vote = self.side if correct else -self.side
        if len(self._votes) == self.reserve.window:
            self._sum -= self._votes[0]
        self._votes.append(vote)
        self._sum += vote
        if len(self._votes) == self.reserve.window:
            self.side = 1 if self._sum > 0 else -1
        self.paid += 1
        self.pending = False
