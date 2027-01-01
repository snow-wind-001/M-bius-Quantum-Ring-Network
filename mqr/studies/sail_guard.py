"""Optional short calibration on isolated legal boards with versioned fallback."""
from __future__ import annotations

from mqr.studies.sail_calibration import Calibration, MASKS, VOTES
import numpy as np


def identify(bits: list[int]) -> int:
    """Invert the four independent tests 0, 1, 2 and 4."""
    if len(bits)!=4 or any(y not in (0,1) for y in bits):
        raise ValueError('Four binary answers required')
    d = bits[0]
    lag = sum((y^d)<<j for j,y in enumerate(bits[1:]))
    return 2*lag+d


def verdict(bits: list[int], permitted: tuple[int,...]) -> int | None:
    """Read only the committed prefix, without access to the hidden teacher."""
    if any(y not in (0,1) for y in bits):
        raise ValueError('Non-binary response')
    n = len(bits)
    if n<4:
        return None
    if n==4:
        guess = identify(bits)
        return guess if guess in permitted else None
    if n==5:
        return None
    if n>7:
        raise ValueError('Excess calibration receipts')
    dist = (VOTES[list(MASKS[:n])] != np.array(bits)[:,None]).sum(0)
    return int(dist.argmin()) if n==7 or dist.min()==0 else None


class Guard:
    """Live and original factor values per user. Update one pair after all checks."""
    def __init__(self):
        self.current = {},{}
        self.first = {},{}
        self.key = None
        self.probe = None
        self.permitted = ()
        self.count = 0

    @staticmethod
    def lookup(book: tuple, key: tuple) -> int | None:
        sides,lags = book
        text,signal = key
        if text in sides and signal in lags:
            return 2*lags[signal]+sides[text]
        return None

    def start(self, item: tuple, policy: str = 'guard') -> None:
        if (not isinstance(item,tuple) or len(item)!=2 or
                not all(isinstance(x,str) and x.strip() for x in item)):
            raise ValueError('Expected an instruction and an alias')
        if self.key is not None or policy not in ('guard','wake','full'):
            raise ValueError('Invalid calibration')
        self.key = item
        books = {'guard':[self.current], 'wake':[self.current,self.first], 'full':[]}
        self.permitted = tuple(h for b in books[policy] if (h:=self.lookup(b,item)) is not None)
        self.probe = Calibration(np.full(16,1./16),7)

    def ask(self) -> tuple:
        if self.key is None:
            raise ValueError('No current key')
        return self.probe.ask(MASKS[len(self.probe.bits)])

    def cancel(self) -> None:
        self.key = self.probe = None

    def settle(self, correct: bool) -> tuple[int,str] | None:
        if self.key is None:
            raise ValueError('No action')
        self.probe.settle(correct)
        self.count += 1
        code = verdict(self.probe.bits,self.permitted)
        if code is None:
            return None
        current = self.lookup(self.current,self.key)
        first = self.lookup(self.first,self.key)
        event = 'reuse' if code==current else 'wake' if code==first else 'learn'
        text,signal = self.key
        self.first[0].setdefault(text,code%2)
        self.first[1].setdefault(signal,code//2)
        self.current[0][text],self.current[1][signal] = code%2,code//2
        self.cancel()
        return code,event

