"""Reversible retirement of derived proposals after one-time routing evidence."""
from __future__ import annotations

import numpy as np

from mqr.studies.shore_agent import Skill, library
from mqr.studies.shore_route import Opinion, Routed


class Resting(Opinion):
    """The initial log odds and the exact original mapping snapshots suffice after promotion."""
    def evidence(self) -> np.ndarray:
        raise RuntimeError('This skill contributed to the router already')

    def posterior(self) -> tuple[np.ndarray,np.ndarray]:
        if not len(self.maps):
            raise RuntimeError('Wake the skill before continuing its Bayesian update')
        return super().posterior()

    def wake(self, names: dict) -> None:
        if not len(self.maps):
            archive = list(zip(names,self.origin))
            maps,source = library(archive)
            if len(maps)!=len(self.log_odds):
                raise ArithmeticError('Prior restoration failed')
            self.maps,self.source = maps,source


class Reversible(Routed):
    """Dense routing with dormant prior snapshots. Never discards user evidence."""
    def __init__(self):
        super().__init__('dense')
        self.sleeps = self.wakes = 0

    def new_skill(self, archive: list, depth: int) -> Skill:
        t = super().new_skill(archive,depth)
        if isinstance(t,Opinion):
            t.origin = np.array([x for _,x in archive],dtype=np.uint8)
        return t

    def activate(self, name: str, key: np.ndarray) -> None:
        if self.active==name:
            return super().activate(name,key)
        super().activate(name,key)
        current = self.book[name]
        if isinstance(current,Resting):
            current.wake(self.names)
            self.wakes += 1
        for w in self.promoted:
            t = self.book[w]
            if w==name or not isinstance(t,Opinion) or not len(t.maps):
                continue
            idle = Resting(np.empty((0,8),dtype=np.uint8),[],t.wins,t.visits,t.receipts)
            idle.origin = t.origin
            idle.log_odds = t.log_odds
            idle.opinion = np.empty((0,0))
            self.book[w] = idle
            self.sleeps += 1

    def payload(self) -> dict:
        frozen = sum(t.origin.nbytes for t in self.book.values() if isinstance(t,Opinion))
        return dict(**super().payload(),origins=frozen)

