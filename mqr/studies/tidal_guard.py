"""Personal confirmations update immediately. Generalization must earn admission later."""
from __future__ import annotations

import numpy as np

from mqr.studies.tidal_semantic import MAP, Semantic

MODES = ('guard', 'write', 'ledger', 'delay')


class Candidate(Semantic):
    """One uncommitted shared matrix. No teacher callback and no extra monitoring labels."""

    def __init__(self, prior: Semantic, rule: str = 'guard'):
        if rule not in MODES or prior.pending or prior.buffer:
            raise ValueError('Need a settled initial state and a known policy')
        super().__init__((prior.x, prior.prior), 'inject')
        self.known = {k: int(v) for k, v in prior.known.items()}
        self.w = prior.w.copy()
        self.evaluate()
        self.rule = rule
        self.shadow = None
        self.batch = []
        self.decisions = []

    def hits(self, w: np.ndarray, keys: list[int]) -> int:
        """Count two transitions per utterance, suppressing their private overrides."""
        op = (self.prior[keys]+self.x[keys] @ w).argmax(1)
        return sum(int(MAP[i, a]==self.known[k, a])
                   for k, i in zip(keys, op, strict=True) for a in (0, 1))

    def update(self) -> None:
        old_w, previous, before = self.w, self.known, self.scores
        super().update()
        proposal = self.w
        new = {k for k, a in self.known if (k, a) not in previous and (k, 1-a) in self.known}
        self.batch.extend(sorted(new))
        live = proposal if self.rule=='write' else old_w
        if len(self.batch)>=8:
            a = self.hits(old_w, self.batch)
            b = None if self.shadow is None else self.hits(self.shadow, self.batch)
            if b is not None and (self.rule=='delay' or (self.rule=='guard' and b>=a+2)):
                live = self.shadow
            self.decisions.append(dict(size=len(self.batch), live=a, candidate=b,
                                       step=float(np.linalg.norm(live-old_w))))
            self.shadow = proposal if self.rule in ('delay', 'guard') else None
            self.batch = []
        self.w = live
        self.evaluate()
        if any(before[k]!=self.scores[k] for k in previous):
            raise ArithmeticError('An earlier certified action changed')
        self.log[-1]['step'] = float(np.linalg.norm(live-old_w))
