"""Delay or reuse the commitment when an alternative question is costly."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoyant_agent import bits
from mqr.studies.dune_agent import candidates
from mqr.studies.reef_guided import Guided, length

ARMS = ('wait','guided','passive','prefer','confident','late_wait','queue')


class Patient(Guided):
    def __init__(self, arm: str='wait'):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(arm if arm in ('passive','queue') else 'guided')
        self.rule = arm
        self.waited = 0

    def request(self, board, pair: tuple, rng, menu) -> tuple[int,bool]:
        a,buy = super().request(board,pair,rng,menu)
        if self.turn==1:
            self.waited = 0
        if self.rule in ('passive','guided'):
            return a,buy
        if not buy:
            self.waited += 1
            return a,False
        q,_,_ = self.review
        ids = list(bits(self.mask))
        p = self.prior[ids]
        p = (p/p.sum()).tolist()

        def excess(which):
            if which==0 or which==self.mask:
                return float('inf')
            sides = [[],[]]
            for k,v in zip(ids,p):
                sides[(which>>k)&1].append(v)
            return 1+length(sides[0])+length(sides[1])-length(p)

        raw = candidates(self.state,pair,self.mask)
        direct,best = excess(raw),excess(self.pending[0])
        substitute = direct<=best+.20+1.e-12
        may_wait = self.rule not in ('prefer','confident') or (
            self.rule=='confident' and self.guess.confidence>=.75)
        if may_wait and self.turn<=24 and self.waited<2 and (best>.05+1.e-12 or not substitute):
            self.waited += 1
            self.review = None
            self.pending = (raw,a,False)
            self.count['deferred'] += 1
            self.count['alternative'] -= int(set(pair)!=set(q))
            return a,False
        self.waited = 0
        if substitute:
            self.count['alternative'] -= int(set(pair)!=set(q))
            self.pending = (raw,a,True)
            self.review = (pair,a,0)
        return a,True
