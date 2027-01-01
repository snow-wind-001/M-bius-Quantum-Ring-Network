"""Adjust waiting from counterfactual mistake counts certified by past purchases."""
from __future__ import annotations

from mqr.studies.buoyant_agent import Cue, bits
from mqr.studies.dune_agent import H, T, single
from mqr.studies.dune_consensus import Consensus

FIXED = {'frozen': 0, 'patient': -3, 'urgent': 4}


def ask(doubled: int, turn: int, n: int, dropped: int, trusted: bool) -> bool:
    """Buy when enough hypotheses would be ruled out. 'turn' is one based."""
    if not (-6 <= doubled <= 6 and 1 <= turn <= 32 and 1 <= n <= 8 and 0 <= dropped <= n):
        raise ValueError('Invalid challenge')
    if not 0 < dropped < n:
        return False
    if not trusted or turn > 24:
        return True
    patience = min(18, max(2, 12 - 2*doubled))
    m = 3 if doubled > 0 else 4
    cutoff = 2 if doubled > 3 and n == 4 else min(n-1, m)
    return dropped >= cutoff - int(turn > patience)


class Compact(Consensus):
    """One signed half-error counter and eight one-byte hypothetical counts per student."""

    def __init__(self, name: str = 'compact'):
        if name not in ('compact', 'compact_table', 'compact_queue', *FIXED):
            raise ValueError(name)
        self.name = name
        super().__init__(name.replace('compact', 'vote') if name.startswith('compact') else 'vote')
        self.debt = self.price = 0
        self.k = self.lag = -1
        self.errors = bytearray(8)
        self.trace = []  # measurement only, unavailable to the policy

    def begin(self, u: str, v: str, cue: Cue, fixed: int | None = None) -> None:
        super().begin(u, v, cue, fixed)
        self.errors = bytearray(8)
        self.price = FIXED.get(self.name, self.debt)
        h = single(self.mask, H)
        active = self.audit[-1][1] and len(self.path) > 1 and h is not None
        self.lag = h if active else -1
        self.k = self.guess.best % 8 if active else -1

    def offer(self, pair: tuple) -> tuple[int, bool]:
        a, buy = super().offer(pair)
        if self.k < 0 or self.fixed is not None:
            return a, buy
        votes = self.pending[0]
        dissent = (self.mask ^ votes if a else votes) >> (8*self.lag)
        for k in bits(dissent):
            self.errors[k] += 1
        pay = ask(self.price, self.turn, self.mask.bit_count(), dissent.bit_count(),
                  bool(self.mask & T[self.k]))
        self.pending = (votes, a, pay)
        self.count['plan_steps'] += 1
        self.count['buy_change'] += int(pay != buy)
        return a, pay

    def finish(self) -> None:
        confirmed = single(self.mask, T)
        before = self.debt
        derives = self.k >= 0 and self.paid > 0 and self.mask.bit_count() == 1
        super().finish()
        observed = self.errors[confirmed] if derives else None
        if derives and confirmed != self.k:
            self.debt = max(-6, min(6, self.debt+2*observed-5))
        self.trace.append((before, self.price, self.k, observed, self.debt))

    def payload(self) -> int:
        """Numerical state above the common policy; excludes audit-only logs."""
        return super().payload() + 12
