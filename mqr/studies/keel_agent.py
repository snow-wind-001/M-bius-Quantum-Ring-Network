"""E16: bounded streaming delay, constrained language updates and active verification."""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, tanh
from typing import Callable

import numpy as np

MODES = ('active','fixed','fifo','short','alone','table','quiet','locked','all','spaced','prior')
ALL = (1<<16)-1
CLOSE = 0x5555
HISTORY = 8


class Delay:
    """Cascade of signed cyclic permutations with overwrite; 0 denotes an empty slot."""
    def __init__(self, width: int = 2, fifo: bool = False):
        if width not in (2,4,8):
            raise ValueError('Unsupported delay width')
        self.fifo = fifo
        self.rows = [0]*width

    def grow(self) -> None:
        if len(self.rows)>=HISTORY:
            raise ValueError('Maximum history reached')
        self.rows += [0]*len(self.rows)

    def push(self, point: int) -> None:
        if type(point) is not int or not 0<=point<=100:
            raise ValueError('Expected a 10x10 move')
        x = 0 if point==100 else point+1
        if self.fifo:
            self.rows = [x]+self.rows[:-1]
            return
        for start,stop in ((0,2),(2,4),(4,8)):
            if start>=len(self.rows):
                break
            # Q rotates right with a minus sign at wrap. The wrapped value
            # is read before replacing it; it becomes the next ring's input.
            tail = self.rows[stop-1]
            self.rows[start:stop] = [-tail]+self.rows[start:stop-1]
            x,self.rows[start] = -self.rows[start],x

    def features(self, pair: tuple[int,int]) -> tuple[int,int]:
        return distances(self.rows,pair)


def distances(rows: list[int], pair: tuple[int,int]) -> tuple[int,int]:
    """Return observed bits and hypotheses preferring point 1, nearest then farthest."""
    a,b = pair
    if a==b or min(a,b)<0 or max(a,b)>=100:
        raise ValueError('Need two distinct placements')
    ax,ay = divmod(a,10)
    bx,by = divmod(b,10)
    seen = picks = 0
    for i,value in enumerate(rows):
        if not value:
            continue
        x,y = divmod(value-1,10)
        d0 = (ax-x)**2+(ay-y)**2
        d1 = (bx-x)**2+(by-y)**2
        seen |= 3<<(2*i)
        picks |= (1 if (d1,b)<(d0,a) else 2)<<(2*i)
    return seen,picks


@dataclass(frozen=True)
class LanguageRow:
    logit: float
    vector: np.ndarray

    @classmethod
    def build(cls, margin: float, raw: np.ndarray) -> LanguageRow:
        h = np.asarray(raw,dtype=float)
        n = np.linalg.norm(h)
        if h.shape!=(32,) or not np.isfinite(margin) or not np.isfinite(n) or n<1.e-10:
            raise ValueError('Bad semantic projection')
        return cls(float(margin),h/n)


class Adapter:
    """32 trainable coefficients. Registered corrections are exact orthogonality constraints."""
    def __init__(self):
        self.w = np.zeros(32)
        self.basis = np.empty((0,32))

    def score(self, x: LanguageRow) -> float:
        return tanh(.5*x.logit)+float(x.vector@self.w)

    def fit(self, x: LanguageRow, bit: int) -> float:
        u = x.vector.copy()
        for _ in range(2):
            u -= (self.basis@u)@self.basis
        n = float(np.linalg.norm(u))
        if n<1.e-6:
            return 0.
        u /= n
        step = float(np.clip((1-2*bit-self.score(x))/n,-.5,.5))
        if np.max(np.abs(self.basis@u),initial=0.)>1.e-10:
            raise ArithmeticError('Old score moved')
        self.w += step*u
        self.basis = np.vstack([self.basis,u])
        return abs(step)


@dataclass(frozen=True)
class Offer:
    choice: int
    buy: bool
    reason: str
    candidates: int


class Coach:
    """No teacher labels, task boundaries or simulator handles. One commitment at a time."""
    def __init__(self, semantic: Callable[[str],LanguageRow], mode: str, phase: int,
                 quota: int = 0):
        if mode not in MODES or not 0<=phase<4 or not 0<=quota<=512:
            raise ValueError('Unknown policy configuration')
        self.mode,self.phase,self.quota = mode,phase,quota
        self.semantic = semantic
        self.delay = Delay(8 if mode in ('fifo','fixed') else 2, mode=='fifo')
        self.adapter = Adapter()
        self.facts = {}
        self.sides = {}
        self.lags = {}
        self.local = {}
        self.override = set()
        self.moves = self.paid = self.steps = self.expansions = self.switches = self.resets = 0
        self.travel = 0.
        self.pending = None

    @property
    def alone(self) -> bool:
        return self.mode=='alone'

    def clear_board(self) -> None:
        if self.pending is not None:
            raise ValueError('Pending move')
        self.delay = Delay(len(self.delay.rows),self.delay.fifo)

    def observe(self, point: int) -> None:
        self.delay.push(point)

    def _key(self, item):
        return item if self.alone else item[0]

    def restrict(self, item: tuple, *, full: bool = False) -> int:
        text,signal = item
        allowed = ALL
        if not self.alone:
            if text in self.sides:
                allowed &= CLOSE<<self.sides[text]
            if signal in self.lags:
                allowed &= 3<<(2*self.lags[signal])
        if item in self.facts:
            allowed &= 1<<self.facts[item]
        elif not full:
            allowed &= self.local.get(item,ALL)
        return allowed

    def direction(self, text: str) -> float:
        if self.mode=='table':
            return .5
        x = self.semantic(text)
        score = tanh(.5*x.logit) if self.mode=='prior' else self.adapter.score(x)
        return 1./(1.+exp(-max(-20.,min(20.,3.*score))))

    def predict(self, item: tuple, feature: tuple[int,int], frozen: bool = False) -> tuple:
        """Estimate from current evidence only. Missing history carries no directional vote."""
        seen,picks = feature
        feasible = self.restrict(item)
        if not feasible:
            raise ArithmeticError('Inconsistent protected constraints')
        live = feasible&seen
        count = live.bit_count()
        ones = live&picks
        if not live:
            p = .5
        elif not ones or ones==live:
            p = float(bool(ones))
        else:
            near,far = (live&CLOSE).bit_count(),(live&~CLOSE).bit_count()
            w = self.direction(item[0]) if near and far else .5
            p = (w*(ones&CLOSE).bit_count()+(1-w)*(ones&~CLOSE).bit_count())/(w*near+(1-w)*far)
        flip = not frozen and self._key(item) in self.override
        return int(p>.5)^int(flip),min(p,1.-p),feasible,count

    def offer(self, text: str, signal: str, pair: tuple[int,int]) -> Offer:
        if self.pending is not None or not text.strip() or not signal.strip():
            raise ValueError('Unresolved choice or missing request')
        item = (text,signal)
        seen,picks = self.delay.features(pair)
        choice,risk,mask,count = self.predict(item,(seen,picks))
        missing = bool(mask&~seen)
        uncertain = missing or risk>.10
        audit = self.mode!='quiet' and (self.moves+self.phase)%4==0
        buy = uncertain or audit
        reason = 'unknown' if missing else 'split' if uncertain else 'audit' if audit else 'reuse'
        if self.mode=='all':
            buy,reason = True,'all'
        if self.mode=='spaced':
            a = self.moves*self.quota+128*self.phase
            buy = (a+self.quota)//512>a//512
            reason = 'spaced' if buy else 'reuse'
        self.pending = (item,seen,picks,choice,buy,mask,len(self.delay.rows))
        return Offer(choice,buy,reason,count)

    def _commit(self, item: tuple, mask: int) -> None:
        self.local[item] = mask
        if not self.alone:
            text,signal = item
            side = None if mask&CLOSE and mask&~CLOSE else int(not mask&CLOSE)
            if side is not None and text not in self.sides:
                if self.mode not in ('table','prior'):
                    self.travel += self.adapter.fit(self.semantic(text),side)
                self.sides[text] = side
            lag = (mask.bit_length()-1)//2
            if mask&~(3<<(lag*2))==0:
                self.lags.setdefault(signal,lag)
        if mask.bit_count()==1:
            self.facts[item] = mask.bit_length()-1
        if not self.alone:
            # A previously inconclusive row may now contradict a frozen component.
            # Discard that tentative row, never its already certified components.
            for other in list(self.local):
                if (item[0]==other[0] or item[1]==other[1]) and not self.restrict(other):
                    del self.local[other]
                    self.resets += 1

    def settle(self, correct: bool | None) -> str:
        if self.pending is None:
            raise ValueError('No action to settle')
        item,seen,picks,choice,buy,mask,width = self.pending
        if (buy and type(correct) is not bool) or (not buy and correct is not None):
            raise ValueError('Receipt must match the purchase decision')
        self.pending = None
        self.moves += 1
        if not buy:
            return 'unpaid'
        self.paid += 1
        key = self._key(item)
        truth = choice^int(not correct)^int(key in self.override)
        keep = picks if truth else seen^picks
        remaining = mask & (keep | (ALL^seen))
        if remaining:
            if remaining!=mask:
                self.steps += 1
                self._commit(item,remaining)
            elif mask.bit_count()==1 and item not in self.facts:
                self._commit(item,remaining)
            # Only increase physical history after a paid contradiction with every
            # candidate in the active range. New registers start empty.
            if (not remaining&((1<<(2*width))-1) and width<8 and self.mode!='short'):
                self.delay.grow()
                self.expansions += 1
                return 'expand'
            return 'update' if remaining!=mask else 'confirm'
        if mask.bit_count()==1 and self.mode!='locked':
            self.override.symmetric_difference_update([key])
            self.switches += 1
            return 'wake' if key not in self.override else 'reverse'
        if item in self.local and item not in self.facts:
            del self.local[item]
            self.resets += 1
        return 'reject'

    def decline(self) -> None:
        """A human may skip a pending request. Its decision still counts as an action."""
        if self.pending is None or not self.pending[4]:
            raise ValueError('No request awaiting review')
        self.moves += 1
        self.pending = None
