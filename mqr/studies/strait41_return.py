"""E41D. Move finite old-behavior constraints into actual historical recall."""
from __future__ import annotations

import numpy as np

from mqr.studies.strait41_alias import Lexicon, UNIFORM, require

ARMS = ('bank','solo','hard','open','fade')


def safe_mix(packet: np.ndarray, shared: np.ndarray) -> tuple:
    """Largest shared fraction in [0,1/2] preserving 3/4 of a signed anchor margin."""
    saved, row, floor = packet[:3],packet[3:6],packet[6]
    initial = float(row@saved)
    change = float(row@(shared-saved))
    share = .5
    if floor>1.e-9 and change < -.5*initial:
        share = .25*initial/(-change)
    w = saved+share*(shared-saved)
    require(0.<=share<=.5 and float(row@w)>=.75*initial-1.e-9,'recall margin')
    return w,share


class Reader(Lexicon):
    """Shared updates and per-course protected recall on user-specific names."""

    def __init__(self, arm: str, direct: bool=False):
        require(arm in ARMS,'policy')
        super().__init__({'hard':'bank','solo':'solo'}.get(arm,'free'),direct)
        self.arm = arm
        self.checked = 0
        self.clips = 0
        self.min_ratio = 1.

    def begin(self, alias: str) -> None:
        super().begin(alias)
        if self.arm in ('fade','bank'):
            previous = [self.read(j)[:3] for j,key in enumerate(self.aliases) if alias==key]
            if previous:
                mean = np.mean(previous,axis=0) if self.arm=='bank' else UNIFORM
                self.shared[alias] = .55*self.p+.25*UNIFORM+.20*mean
        self.verify()

    def recall(self, idx: int) -> np.ndarray:
        if self.arm in ('hard','solo'):
            return super().recall(idx)
        return safe_mix(self.read(idx),self.shared[self.aliases[idx]])[0]

    def verify(self) -> None:
        for i,key in enumerate(self.aliases):
            packet = self.read(i)
            if packet[6] <= 1.e-9:
                continue
            d = packet[3:6]
            init = float(packet[:3]@d)
            ratio = float(d@self.recall(i))/init
            require(ratio>=.75-1.e-8,'old response')
            self.min_ratio = min(self.min_ratio,ratio)
            self.checked += 1
            if self.arm not in ('hard','solo'):
                self.clips += int(safe_mix(packet,self.shared[key])[1]<.5-1.e-9)

    def update(self, delta: np.ndarray, answer: int) -> list:
        result = super().update(delta,answer)
        self.verify()
        return result

    def seal(self) -> None:
        super().seal()
        self.verify()
