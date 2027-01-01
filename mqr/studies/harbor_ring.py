"""E34. Six late-query lanes, O(2) transports, and incremental discrete preference learning."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, sin, pi
from typing import Iterable

import numpy as np

P, LANES, REF = 17, 6, 6
ANGLES = 2*pi/P
INCREMENTS = (0,1,2,3,6,10)
TURN = tuple((cos(ANGLES*i),sin(ANGLES*i)) for i in INCREMENTS)
ALL = (1 << P)-1
POS = tuple(sum(1 << d for d in range(P) if (d+j)%P<8) for j in range(P))


@dataclass(frozen=True)
class Config:
    codec: str = 'orth'
    capacity: int = LANES
    full: bool = False
    pool: bool = False
    reuse: bool = True


ARMS = dict(grow=Config(), reset=Config(reuse=False), full=Config(full=True),
            pool=Config(pool=True), three=Config(capacity=3),
            commute=Config(codec='commute'), packed=Config(codec='bits'),
            packed_full=Config(codec='bits',full=True))


def matrix(slot: int, white: bool) -> np.ndarray:
    """Return a real orthogonal 2x2 operator for proof tests."""
    c,s = TURN[slot]
    return np.diag([1.,-1.]) if white else np.array([[c,-s],[s,c]])


def codebook(ranks: Iterable[int]) -> tuple:
    """Compile public within-color ranks [0,35] into (lane, slot) ground symbols."""
    return tuple(divmod(int(rank),6) for rank in ranks)


class History:
    """One stream at a time. Bits mode packs all six counters inside one 4-byte buffer."""

    def __init__(self, config: Config):
        if config.codec not in ('orth','commute','bits') or not 1<=config.capacity<=LANES:
            raise ValueError('Unsupported codec or capacity')
        self.config = config
        self.live = 0
        self.slots = {}
        self.packed = np.zeros(1,dtype=np.uint32) if config.codec=='bits' else None
        if self.packed is None and (config.pool or config.full):
            self.slots = {k:np.zeros(2,np.float16) for k in range(config.capacity)}
        if config.full:
            for k in range(config.capacity):
                self.enroll(k)
        self.steps = self.shadow = self.reserved = self.running = 0
        self.peak = self.bytes

    @property
    def bytes(self) -> int:
        return 4 if self.packed is not None else 4*len(self.slots)

    def enroll(self, k: int) -> bool:
        """Allocate once, after seeing a late cue. It affects only following histories."""
        if k==REF or self.live & (1<<k) or self.live.bit_count()>=self.config.capacity:
            return False
        if self.packed is None and k not in self.slots:
            self.slots[k] = np.zeros(2,np.float16)
        self.live |= 1<<k
        return True

    def read(self, moves: Iterable[int], table: tuple, held: int = 0) -> None:
        """Stream a 96-ply game. A lane updates only on its twelve addressed events."""
        active = self.live
        packed = self.packed
        if packed is not None:
            packed[0] = 0
        else:
            for k,h in self.slots.items():
                if active & (1<<k):
                    h[:] = (1.,0.)
        self.peak = max(self.peak,self.bytes)
        self.reserved += self.bytes
        self.running += active.bit_count()
        kind = self.config.codec
        for t,point in enumerate(moves):
            if t>=72:
                continue
            k,i = table[point]
            if not active & (1<<k):
                continue
            self.steps += 1
            self.shadow += int(not held & (1<<k))
            if packed is not None:
                word = int(packed[0])
                phase = (word >> (5*k)) & 31
                new = (-phase if t%2 else phase+INCREMENTS[i])%P
                packed[0] = word ^ ((phase ^ new) << (5*k))
            else:
                h = self.slots[k]
                if t%2:
                    if kind=='orth':
                        h[1] = -h[1]
                else:
                    c,s = TURN[i]
                    x,y = float(h[0]),float(h[1])
                    h[0],h[1] = c*x-s*y,s*x+c*y
        if t!=95:
            raise ValueError('Expected a 96-ply history before any cue')

    def phase(self, k: int) -> int:
        if k==REF or not self.live & (1<<k):
            return 0
        if self.packed is not None:
            return (int(self.packed[0]) >> (5*k)) & 31
        x,y = self.slots[k]
        return round(atan2(float(y),float(x))/ANGLES)%P


def single(mask: int) -> bool:
    return mask>0 and not (mask & (mask-1))


def vote(mask: int, feature: int) -> bool:
    return 2*(mask & POS[feature]).bit_count()>mask.bit_count()


class Student:
    """Own one streaming encoder and 17-bit feasible sets keyed by ordered endpoint pairs."""

    def __init__(self, config: Config):
        self.history = History(config)
        self.version = {}
        self.count = {}
        self.pending = None
        self.held = 0

    def start(self, pair: tuple) -> int:
        """A prospective prior. Looking up a task must never create or modify a record."""
        if pair in self.version:
            return self.version[pair]
        a,b = pair
        if b!=REF and self.history.config.reuse:
            x = self.version.get((a,REF),ALL)
            y = self.version.get((b,REF),ALL)
            if single(x) and single(y):
                return 1<<((x.bit_length()-y.bit_length())%P)
        return ALL

    def offer(self, pair: tuple, cue: int) -> tuple:
        """Commit after the history. The receiver observes the hidden verdict only if buying."""
        if self.pending is not None:
            raise RuntimeError('Unsettled offer')
        mask = self.start(pair)
        bank = self.history
        a,b = pair
        value = (bank.phase(a)-bank.phase(b)+cue)%P
        ready = bool(bank.live & (1<<a) and (b==REF or bank.live & (1<<b)))
        ballot = mask & POS[value]
        decision = int(2*ballot.bit_count()>mask.bit_count())
        probe = ready and self.count.get(pair,0)%8==0
        buy = bool(ready and (probe or ballot not in (0,mask)))
        self.pending = pair,mask,value,ready,decision,buy
        return decision,buy,int(probe)

    def settle(self, correct: bool | None) -> int:
        """Apply a paid binary verdict. A contradiction removes the inherited prior."""
        if self.pending is None:
            raise RuntimeError('No action')
        pair,mask,value,ready,decision,buy = self.pending
        if buy != (correct is not None):
            raise ValueError('Receipt mismatch')
        self.pending = None
        reset = 0
        self.count[pair] = self.count.get(pair,0)+int(ready)
        if buy:
            y = decision if correct else 1-decision
            compatible = POS[value] if y else ALL^POS[value]
            new = mask & compatible
            reset = int(new==0)
            mask = new or compatible
        self.version[pair] = mask
        for k in pair:
            self.history.enroll(k)
        a,b = pair
        if b==REF:
            self.held &= ~(1<<a)
            if single(mask):
                self.held |= 1<<a
        return reset


@lru_cache(maxsize=4096)
def successes(mask: int) -> tuple:
    """Correct q values out of all 17, indexed by truth plus true-minus-read phase."""
    pred = tuple(vote(mask,q) for q in range(P))
    return tuple(sum(((q+d)%P<8)==pred[q] for q in range(P)) for d in range(P))
