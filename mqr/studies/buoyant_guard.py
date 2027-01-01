"""Restrict semantic writes to confirmed keys while reusing cross-lesson constraints."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoyant_agent import ALL, MATCH, SIZES, Cue, Student

GROUPS = ('guard', 'local', 'resolved', 'ask', 'residual', 'kernel', 'static', 'late', 'fifo', 'table')


class Grounded(Student):
    """Base logits for untouched phrases. Hard semantic reads use a protected row."""

    def __init__(self, policy: str = 'guard'):
        if policy not in GROUPS:
            raise ValueError(policy)
        super().__init__('active' if policy in ('guard', 'kernel', 'residual') else policy)
        self.policy = policy
        self.semantic = policy == 'kernel'

    def _feasible(self, ids: tuple) -> int:
        mask = self.edges.get(ids, ALL)
        for r, i in enumerate(ids):
            if i < 0:
                continue
            if i in self.labels:
                label = int(self.mem[r].scores(self.cues[i].vector[None])[0].argmax())
                mask &= MATCH[r][label]
            else:
                mask &= self.domain[i]
        if not mask:
            raise ValueError('Conflicting protected instructions')
        return mask

    def _prior(self, query: tuple[Cue, ...]) -> np.ndarray:
        if self.policy != 'residual':
            return super()._prior(query)
        result = []
        for r, (x, n) in enumerate(zip(query, SIZES)):
            p = x.options.copy()
            bank = self.mem[r]
            if len(bank.labels):
                k = np.exp(18.*(bank.keys @ x.vector - .65))
                prior = np.stack([self.cues[self.index[(r, key.tobytes())]].options for key in bank.keys])
                error = np.eye(n)[bank.labels] - prior
                p += (k @ error)/(2. + k.sum())
            p = np.maximum(p, .001)
            result.append(Cue(x.vector, p/p.sum()))
        return super()._prior(tuple(result))
