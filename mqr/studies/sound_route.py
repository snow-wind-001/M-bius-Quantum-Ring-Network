"""E18. Admit an optional circular readout only after scoring on separate roots."""
from __future__ import annotations

from math import log
import numpy as np

from mqr.studies.sound_agent import Navigator


class Selector:
    """Eight-lag readout. Count one out-of-root comparison per modifier and confirmed root."""
    def __init__(self, mode: str):
        if mode not in ('pooled','separate','always','never','strict','early','early_strict'):
            raise ValueError('Unknown routing policy')
        self.mode = mode
        self.evidence = {}
        self.active,self.owned = {},set()
        self.balances,self.scores = {},{}
        self.events = []

    def add(self, mod: str, root: str, delta: int) -> None:
        if not mod or type(delta) is not int or not 0<=delta<8:
            raise ValueError('Invalid position')
        witnesses = self.evidence.setdefault(mod,{})
        if root in witnesses:
            return
        witnesses[root] = delta
        first = next(iter(witnesses.values()))
        self.balances[mod] = self.balances.get(mod,0.) + (
            0. if len(witnesses)==1 else log(8*.94) if delta==first else log(8*.06/7))
        pi = np.array([.02,.5,.98]) if self.mode in ('pooled','strict','early','early_strict') else np.array([.5])
        ratios = {m:np.exp(v) for m,v in self.balances.items()}
        hyper = np.ones_like(pi)/len(pi)
        for x in ratios.values():
            hyper *= 1.-pi+pi*x
            hyper /= hyper.sum()
        for m,x in ratios.items():
            chance = float(hyper@(pi*x/(1.-pi+pi*x)))
            self.scores[m] = chance
            witnessed = len(self.evidence[m])>=2 or self.mode in ('early','early_strict')
            approve = self.mode=='always' or self.mode!='never' and witnessed and chance>=.85
            if approve and m not in self.active:
                # The cyclic permutation sends lag i to i + shift modulo eight.
                self.active[m] = (np.arange(8,dtype=np.uint8)+next(iter(self.evidence[m].values())))%8
                self.events.append((m,'wake' if m in self.owned else 'activate'))
                self.owned.add(m)
            if not approve and m in self.active:
                del self.active[m]
                self.events.append((m,'sleep'))


class Routed(Navigator):
    """An exact local certificate overrides votes, including any mistaken shared prior."""
    def __init__(self, semantic, policy: str = 'pooled', *, learned: dict | None = None):
        super().__init__(semantic,'cautious' if policy in ('strict','early_strict') else 'shared',learned=learned)
        self.router = Selector(policy)
        self.counters = {}

    def components(self, item: tuple) -> tuple:
        text,root,mod = item
        lag = self.exact.get((root,mod))
        base = self.address.get(root,self.learned.get(root))
        if lag is None and base is not None:
            if not mod:
                lag = base
            elif mod in self.router.active:
                lag = int(self.router.active[mod][base])
        return lag,self.polarity.get(text)

    def belief(self, item: tuple) -> np.ndarray:
        rec = self.book.get(item)
        if rec is not None and rec.saved is not None:
            q = np.zeros(16)
            q[rec.saved] = 1.
            return q
        return super().belief(item)

    def offer(self, text: str, root: str, mod: str, pair: tuple):
        ans = super().offer(text,root,mod,pair)
        if mod:
            use = int(mod in self.router.active)
            record = self.counters.setdefault(mod,[0,0,0])
            record[0] += 1
            record[1] += use
            if (root,mod) not in self.exact and (root in self.address or root in self.learned):
                record[2] += use
        return ans

    def _register(self, item: tuple, code: int) -> None:
        super()._register(item,code)
        text,root,mod = item
        start = self.address.get(root,self.learned.get(root))
        if mod and start is not None:
            self.router.add(mod,root,(code//2-start)%8)
        elif not mod:
            for (r,m),lag in self.exact.items():
                if r==root and m:
                    self.router.add(m,root,(lag-code//2)%8)

