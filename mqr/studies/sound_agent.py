"""E18. Asynchronous address and operator learning from ordinary binary Go decisions."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import exp, tanh

import numpy as np

from mqr.studies.keel_agent import Delay, Offer


MODES = ('shared','isolated','literal','blind','queue','scheduled','all','short','cautious','fast')
LOG_ODDS = np.log(47./3.)


@lru_cache(maxsize=272)
def ballots(mask: int, width: int) -> np.ndarray:
    """Map each lag and direction to its preferred action for one observed menu."""
    a = np.array([(mask>>i)&1 for i in range(2*width)],dtype=np.int16)
    a.setflags(write=False)
    return a


@dataclass
class Record:
    """Conditional evidence for one exact request. The hint is set before any answers."""
    wins: np.ndarray
    hint: int | None
    paid: int = 0
    seen: int = 0
    saved: int | None = None
    closed: int | None = None
    ledger: list = field(default_factory=list)

    def plausible(self, fast: bool = False) -> np.ndarray:
        bound = int(self.wins.max())-3
        if self.hint is not None:
            bound = max(bound,int(self.wins[self.hint])-(1 if fast else 2))
        return self.wins>bound


class Navigator:
    """Persistent signed-delay student. No teacher reference or course identifier.

    A request is (preference text, address, optional shift). Each score vector
    has 2 * width entries. A registered hint does not eliminate alternatives.
    """
    def __init__(self, semantic, mode: str = 'shared', *, quota: int = 0, horizon: int = 1280,
                 phase: int = 0, learned: dict | None = None):
        if mode not in MODES or horizon<1 or not 0<=quota<=horizon or not 0<=phase<horizon:
            raise ValueError('Invalid mode or schedule')
        self.semantic,self.mode = semantic,mode
        self.quota,self.horizon,self.phase = quota,horizon,phase
        self.width = 4 if mode=='short' else 8
        self.delay = Delay(self.width,mode=='queue')
        self.book,self.address,self.shifts,self.polarity,self.exact = {},{},{},{},{}
        self.learned = dict(learned or {})
        if any(type(k) is not str or type(v) is not int or not 0<=v<self.width for k,v in self.learned.items()):
            raise ValueError('Bad imported address')
        self.moves = self.paid = self.conflicts = 0
        self.pending = None
        self.changes = []

    def clear_board(self) -> None:
        if self.pending is not None:
            raise ValueError('Pending action')
        self.delay = Delay(self.width,self.mode=='queue')

    def observe(self, point: int) -> None:
        self.delay.push(point)

    def components(self, item: tuple) -> tuple:
        text,root,mod = item
        if self.mode=='isolated':
            return None,None
        side = self.polarity.get(text)
        lag = self.exact.get((root,mod))
        if lag is None:
            start = self.address.get(root,self.learned.get(root))
            if start is not None:
                if not mod:
                    lag = start
                elif self.mode!='literal' and mod in self.shifts:
                    lag = (start+self.shifts[mod])%self.width
        return lag,side

    def hint(self, item: tuple) -> int | None:
        lag,side = self.components(item)
        if self.mode=='cautious' or lag is None or side is None:
            return None
        return 2*lag+side

    def belief(self, item: tuple) -> np.ndarray:
        """Use cross-request evidence only for voting. Certification uses raw local counts."""
        row = self.book.get(item)
        lag,side = self.components(item)
        near = .5 if self.mode=='blind' else 1./(1.+exp(-3.*tanh(self.semantic(item[0]).logit/2)))
        if side is not None:
            near = .98 if not side else .02
        scores = np.full(self.width,1./self.width)
        if lag is not None:
            scores *= .03
            scores[lag] += .97
        q = np.outer(scores,(near,1-near)).ravel()
        if row is not None:
            q *= np.exp(LOG_ODDS*(row.wins-row.wins.max()))
        return q/q.sum()

    def offer(self, text: str, root: str, mod: str, pair: tuple[int,int]) -> Offer:
        if (self.pending is not None or not text.strip() or not root.strip()
                or not isinstance(mod,str) or self.mode=='scheduled' and self.moves>=self.horizon):
            raise ValueError('Invalid or repeated offer')
        seen,picks = self.delay.features(pair)
        if seen!=(1<<(2*self.width))-1:
            raise ValueError('Need a fully observed address range')
        item = text,root,mod
        q = self.belief(item)
        x = ballots(picks,self.width)
        p = float(x@q)
        choice = int(p>.5+1.e-12)
        if item not in self.book:
            self.book[item] = Record(np.zeros(len(x),dtype=np.int32),self.hint(item))
        row = self.book[item]
        select = row.plausible(self.mode=='fast')
        split = bool(x[select].min()!=x[select].max())
        buy = split
        if self.mode=='all':
            buy = True
        if self.mode=='scheduled':
            a = self.moves*self.quota+self.phase
            buy = (a+self.quota)//self.horizon>a//self.horizon
        self.pending = item,picks,choice,buy
        return Offer(choice,buy,'split' if split else 'reuse',int(select.sum()))

    def _register(self, item: tuple, code: int) -> None:
        """First version is immutable. Contradictory local evidence remains usable."""
        text,root,mod = item
        lag,side = divmod(code,2)
        self.changes.append([self.moves,self.paid,list(item),code])
        if self.mode=='isolated':
            return
        def retain(table,key,value):
            if table.setdefault(key,value)!=value:
                self.conflicts += 1
        retain(self.polarity,text,side)
        retain(self.exact,(root,mod),lag)
        if not mod:
            retain(self.address,root,lag)
        elif self.mode!='literal':
            base = self.address.get(root,self.learned.get(root))
            if base is not None:
                retain(self.shifts,mod,(lag-base)%self.width)

    def settle(self, correct: bool | None) -> str:
        if self.pending is None:
            raise ValueError('Nothing to settle')
        item,picks,choice,buy = self.pending
        if (buy and type(correct) is not bool) or (not buy and correct is not None):
            raise ValueError('Wrong receipt type')
        self.pending = None
        self.moves += 1
        row = self.book[item]
        row.seen += 1
        if not buy:
            return 'reuse'
        y = choice^int(not correct)
        row.wins += ballots(picks,self.width)==y
        row.paid += 1
        self.paid += 1
        row.ledger.append((picks,y))
        rivals = row.plausible(self.mode=='fast')
        if row.saved is None and rivals.sum()==1:
            row.saved = int(rivals.argmax())
            row.closed = row.paid
            self._register(item,row.saved)
            return 'commit'
        return 'update'

    def decline(self) -> None:
        if self.pending is None or not self.pending[-1]:
            raise ValueError('No pending purchase')
        self.book[self.pending[0]].seen += 1
        self.pending = None
        self.moves += 1

