"""Constant-space streaming readout and verifiable, per-phrase correction state."""
from __future__ import annotations

from hashlib import sha256
import json
from math import isfinite

from mqr.studies.jetty_pair import Check, opposite


def spin(x: float, y: float, t: int) -> tuple[float,float]:
    """Exact signed permutation, R^t. Angles are multiples of a quarter turn."""
    return ((x,y),(-y,x),(-x,-y),(y,-x))[t%4]


class Inbox:
    """Two rotating address pairs. No history or read key needed while receiving."""
    def __init__(self):
        self.h = [(0.,0.),(0.,0.)]
        self.phase = 0

    def receive(self, sender: int, weight: float, value: float) -> None:
        if (sender not in (0,1) or not isfinite(weight) or weight<=0 or
                not isfinite(value) or abs(value)>1):
            raise ValueError('Invalid event')
        self.phase = (self.phase+1)%4
        self.h = [(-y,x) for x,y in self.h]
        a,b = self.h[sender]
        x,y = spin(weight*value, weight, self.phase)
        self.h[sender] = a+x,b+y

    def read(self, sender: int) -> float:
        if sender not in (0,1):
            raise ValueError('Unknown sender')
        x,y = spin(*self.h[sender], -self.phase)
        if not isfinite(x) or not isfinite(y) or y<=0:
            raise ValueError('No usable messages')
        return x/y


def key(s: str) -> str:
    if not s.strip() or opposite(s)==s:
        raise ValueError('Missing color pair')
    return min(s,opposite(s))


class Registry:
    """One pending action at a time. Adapt one orientation per exchange pair.

    The base scores must stay frozen for the lifetime of this registry.
    """
    def __init__(self, root: str, old: tuple[str,...], symmetric: bool = False):
        self.root = root
        self.old = frozenset(map(key,old))
        self.symmetric = symmetric
        self.history = {}
        self.checks = {}
        self.pending = None

    def prediction(self, query: str, base: int) -> int:
        if base not in (0,1):
            raise ValueError('Expected left or right')
        c = self.checks.get(key(query))
        return base ^ int(c is not None and c.choice==1)

    def offer(self, query: str, base: int, disagree: bool) -> tuple[int,bool]:
        if self.pending is not None:
            raise ValueError('Unresolved action')
        route = self.prediction(query,base)
        k = key(query)
        if k in self.old:
            return route,False
        c = self.checks.setdefault(k,Check(self.symmetric))
        if c.paid>=8 or c.choice is not None:
            return route,False
        self.pending = k,bool(disagree),c.validating
        return base ^ int(c.validating),True

    def settle(self, correct: bool) -> None:
        if self.pending is None or type(correct) is not bool:
            raise ValueError('Missing request or invalid verdict')
        k,disagree,testing = self.pending
        support = (1 if correct!=testing else -1) if disagree else 0
        self.checks[k].settle(support)
        self.history.setdefault(k,[]).append(support)
        self.pending = None

    def pack(self) -> bytes:
        """Only resolved updates can cross the restart boundary."""
        if self.pending is not None:
            raise ValueError('Pending action')
        data = [self.root,sorted(self.old),self.symmetric,self.history]
        body = json.dumps(data,sort_keys=True,separators=(',',':')).encode()
        return sha256(body).digest()+body

    @classmethod
    def resume(cls, data: bytes, root: str, old: tuple[str,...], symmetric: bool = False):
        if sha256(data[32:]).digest()!=data[:32]:
            raise ValueError('Corrupt registry')
        parent, locked, flag, histories = json.loads(data[32:])
        out = cls(root,old,symmetric)
        if parent!=root or locked!=sorted(out.old) or flag is not symmetric:
            raise ValueError('Registry belongs to a different frozen student or policy')
        for k,rows in histories.items():
            if k in out.old or key(k)!=k or not rows:
                raise ValueError('Invalid key')
            c = Check(symmetric)
            for v in rows:
                if type(v) is not int:
                    raise ValueError('Invalid vote')
                c.settle(v)
            out.checks[k] = c
            out.history[k] = rows
        if data!=out.pack():
            raise ValueError('Noncanonical image')
        return out
