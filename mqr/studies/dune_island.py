"""Permit transfer only after paid local evidence supports a composition order."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_agent import Learner, T, rotate, single

ARMS = ('island','shuffle','separate','late','global','soft','queue','table','adaptive',
        'reset','blind','exact')


class Local(Learner):
    """Per-connected-component evidence, with only confirmed relation outcomes counted."""

    def __init__(self, name: str = 'island'):
        if name not in ARMS:
            raise ValueError(name)
        self.policy = name
        super().__init__({'reset':'separate','exact':'certify'}.get(name, name if name in
            ('shuffle','separate','late','queue','table','blind') else 'transfer'))
        self.credits = {}
        self.audit = []

    def support(self, u: str) -> tuple[int,int]:
        if self.policy == 'global':
            nodes = self.maps.keys()
        else:
            nodes = {u}
            q = [u]
            while q:
                for v in self.maps.get(q.pop(), {}):
                    if v not in nodes:
                        q.append(v)
                        nodes.add(v)
        return tuple(sum(self.credits[n][j] for n in nodes if n in self.credits) for j in (0,1))

    def _proposal(self, u: str, v: str, cue: Cue) -> tuple:
        mask, prior, path, mix = super()._proposal(u, v, cue)
        if len(path)<=1 or self.policy in ('separate','reset','soft'):
            return mask, prior, path, mix
        a, b = self.support(u)
        idx = 2
        if max(a, b)>=2 and (a != b or np.array_equal(mix[0], mix[1])):
            idx = int(b > a)
        return mask, np.outer(prior.reshape(4,8).sum(1), mix[idx]).ravel(), path, mix

    def begin(self, u: str, v: str, cue: Cue, fixed: int | None = None) -> None:
        super().begin(u, v, cue, None if self.policy in ('adaptive','reset') else fixed)
        active = self.prior.reshape(4,8).sum(0).max() > .5
        self.audit.append((self.support(u), bool(active), self.guess.best % 8))

    def finish(self) -> None:
        if self.current is None:
            raise ValueError('No active lesson')
        u, _, _ = self.current
        k = single(self.mask, T)
        path = self.path
        super().finish()
        if self.paid and k is not None and len(path)>1:
            a = self.credits.get(u, (0, 0))
            self.credits[u] = tuple(x+(1 if rotate(path, bool(j), self.arm == 'table')==k else -3)
                                    for j,x in enumerate(a))

    def payload(self) -> int:
        return super().payload()+10*len(self.credits)

