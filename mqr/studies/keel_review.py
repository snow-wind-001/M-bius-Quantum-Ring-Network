"""E16 service revision: resolve unseen rivals and count audits per instruction."""
from __future__ import annotations

from dataclasses import replace

from mqr.studies.keel_agent import Coach, Delay, Offer


class Reviewer(Coach):
    """Controlled online changes. The old engine remains available for counterfactual runs."""
    def __init__(self, semantic, phase: int, *, broaden: bool = True, per_key: bool = True,
                 width: int = 2, mode: str = 'active'):
        super().__init__(semantic,mode,phase)
        if mode not in ('active','table','prior') or width not in (2,8):
            raise ValueError('Invalid review policy')
        self.delay = Delay(width)
        self.broaden = broaden
        self.per_key = per_key
        self.by_text = {}

    def offer(self, text: str, signal: str, pair: tuple[int,int]) -> Offer:
        suggestion = super().offer(text,signal,pair)
        if not self.per_key:
            return suggestion
        # Offset uses order of first appearance, not target, position or task boundaries.
        phase = self.by_text.setdefault(text,(self.phase+len(self.by_text))%4)
        self.by_text[text] = (phase+1)%4
        if suggestion.reason in ('split','unknown'):
            return suggestion
        audit = phase==0
        self.pending = (*self.pending[:4],audit,*self.pending[5:])
        return replace(suggestion,buy=audit,reason='audit' if audit else 'reuse')

    def settle(self, correct: bool | None) -> str:
        before = self.pending
        event = super().settle(correct)
        if (self.broaden and before[4] and before[-1]<8 and event in ('confirm','update')
                and self.restrict(before[0])>>(2*before[-1])):
            self.delay.grow()
            self.expansions += 1
            return 'probe'
        return event
