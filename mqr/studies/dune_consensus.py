"""Cross-check competing maps without revising a single confirmed response."""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_agent import rotate
from mqr.studies.dune_forest import Forest


def independent_paths(graph: dict, u: str, v: str) -> list[tuple]:
    """Greedy edge-disjoint shortest walks. No probabilistic independence assumption."""
    if u==v:
        raise ValueError('Distinct endpoints required')
    used, paths = set(), []
    while True:
        q, prev = deque([u]), {u:None}
        while q and v not in prev:
            a = q.popleft()
            for b in graph.get(a,{}):
                if b not in prev and (a,b) not in used:
                    prev[b] = a
                    q.append(b)
        if v not in prev:
            return paths
        t, arcs = v, []
        while t!=u:
            b = prev[t]
            arcs.append(graph[b][t])
            used.update(((b,t),(t,b)))
            t = b
        paths.append(tuple(reversed(arcs)))


class Consensus(Forest):
    """Use only paid, confirmed edges to prioritize questions on previously unseen pairs."""

    def __init__(self, mode: str='vote'):
        if mode not in ('vote','vote_table','vote_queue'):
            raise ValueError(mode)
        super().__init__({'vote_table':'table','vote_queue':'queue'}.get(mode,'forest'))

    def panel(self, u: str, v: str) -> tuple:
        if (u,v) in self.shortcuts or v in self.maps.get(u,{}):
            return ()
        edges = {a:row.copy() for a,row in self.maps.items()}
        for (a,b),k in self.shortcuts.items():
            edges[a][b] = k
        return tuple(rotate(p, table=self.arm=='table') for p in independent_paths(edges,u,v))

    def _proposal(self, u: str, v: str, cue: Cue) -> tuple:
        mask, prior, path, mix = super()._proposal(u,v,cue)
        if len(path)<2:
            return mask,prior,path,mix
        votes = self.panel(u,v)
        if len(votes)>=2:
            k,n = Counter(votes).most_common(1)[0]
            g = np.full(8, .125)
            if n*2>len(votes):
                g *= .05
                g[k] += .95
            prior = np.outer(prior.reshape(4,8).sum(1),g).ravel()
        return mask,prior,path,mix

    def begin(self, u: str, v: str, cue: Cue, fixed: int | None = None) -> None:
        super().begin(u,v,cue,fixed)
        votes = self.panel(u,v)
        if len(votes)>1:
            self.count['panels'] += 1
            self.count['split'] += int(len(set(votes))>1)
            self.count['plurality'] += int(max(Counter(votes).values())*2>len(votes))

