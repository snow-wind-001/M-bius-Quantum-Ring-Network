"""Inductive frame memory. Separate direct exceptions from the composable spanning forest."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_agent import H, T, INV, GROUP, rotate, single, candidates
from mqr.studies.dune_island import Local

ARMS = ('forest', 'soft', 'exact', 'separate', 'late', 'queue', 'table', 'fixed', 'sorted')


class Forest(Local):
    """An undirected confirmed forest plus direct, non-transitive answers for cycle edges."""

    def __init__(self, name: str = 'forest'):
        if name not in ARMS:
            raise ValueError(name)
        super().__init__({'soft':'island'}.get(name, name if name in ('separate','exact','table','queue')
                                             else 'island'))
        self.variant = name
        self.shortcuts = {}
        self.isolate = name not in ('soft','exact','separate')

    def _proposal(self, u: str, v: str, cue: Cue) -> tuple:
        mask, prior, path, mix = super()._proposal(u,v,cue)
        if (u,v) in self.shortcuts:
            k = self.shortcuts[u,v]
            if not mask & T[k]:
                raise ValueError('Conflict with recorded mapping')
            return mask & T[k], prior, (k,), mix
        if len(path)>1 and self.variant in ('fixed','sorted'):
            probs = prior.reshape(4,8)
            active = probs.sum(0).max() > .5
            if self.variant=='fixed' or active:
                k = rotate(path if self.variant=='fixed' else tuple(sorted(path)))
                p = np.full(8, .05/8)
                p[k] += .95
                prior = np.outer(probs.sum(1),p).ravel()
        return mask, prior, path, mix

    def offer(self, pair: tuple) -> tuple[int,bool]:
        if not self.isolate:
            return super().offer(pair)
        if not self.opened or self.pending or self.turn >= 32:
            raise ValueError('No open turn')
        one = candidates(self.state, pair, self.mask)
        a = (one >> self.guess.best) & 1
        n = self.mask.bit_count()
        dropped = (self.mask ^ one if a else one).bit_count()
        smaller = min(dropped, n-dropped)
        if not smaller:
            buy = False
        elif self.turn >= 23:
            buy = True
        elif self.guess.confidence >= .5 and n>=3:
            buy = dropped >= (n-1)*(.65 if self.turn < 12 else .45)
        else:
            buy = smaller >= n*(.32 if self.turn < 12 else .20)
        self.pending = (one,a,buy)
        self.count['choices'] += 1
        self.turn += 1
        return a,buy

    def finish(self) -> None:
        if self.current is None:
            raise ValueError('No active lesson')
        u,v,_ = self.current
        k = single(self.mask, T)
        added = self.isolate and self.paid and k is not None and u not in self.maps.get(v,{})
        path = self.path
        super().finish()
        if added and path:
            # Never replace a tree arc or use a shortcut to predict an unseen pair.
            if (u,v) not in self.shortcuts:
                self.shortcuts[u,v] = k
                self.shortcuts[v,u] = INV[k]
                self.count['direct'] += 1
                if k!=rotate(path, table=self.arm=='table'):
                    self.count['conflict'] += 1
            else:
                self.count['edge'] -= 1
                self.freq[k] -= 1
            del self.maps[u][v]
            del self.maps[v][u]

    def payload(self) -> int:
        return super().payload()+len(self.shortcuts)*5

