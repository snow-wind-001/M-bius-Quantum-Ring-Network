"""E17. Online model selection on precommitted noisy receipts for two legal actions."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import exp, tanh

import numpy as np

from mqr.studies.keel_agent import Delay, Offer, ALL

MODES = ('soft', 'local', 'uniform', 'static', 'deep', 'fifo', 'scheduled', 'every', 'silent')
WIDTHS = (2, 4, 8)


@lru_cache(maxsize=768)
def votes(seen: int, picks: int) -> np.ndarray:
    """[3,8,2] votes for action one, absent history casts a neutral vote."""
    full = np.array([float((picks>>i)&1) if (seen>>i)&1 else .5 for i in range(16)]).reshape(8,2)
    out = np.stack([full]*3)
    for z, width in enumerate(WIDTHS):
        out[z,width:] = .5
    out.setflags(write=False)
    return out


@dataclass
class Contest:
    """One alias, three prequential Brier risks. The full shadow history is always charged."""
    current: int = 0
    used: set = field(default_factory=lambda:{0})
    risk: np.ndarray = field(default_factory=lambda:np.zeros(3))
    count: int = 0

    def settle(self, pre: np.ndarray, bit: int) -> str:
        self.count += 1
        self.risk = .9*self.risk + (pre-bit)**2
        score = self.risk + np.array([0., .015, .045])
        choice = int(score.argmin())
        if self.count < 3 or score[self.current]-score[choice] <= .15:
            return 'freeze' if choice!=self.current else 'reuse'
        event = 'sleep' if choice<self.current else ('wake' if choice in self.used else 'expand')
        self.current = choice
        self.used.add(choice)
        return event


class Learner:
    """Keep exact local posteriors until another paid edge changes a shared marginal.

    Each posterior has shape [8 delays, 2 directions]. Cross-edge updates project
    to independent marginals. This is a bounded filter, not exact graph inference.
    """
    def __init__(self, semantic, phase: int, mode: str = 'soft', *, quota: int = 0):
        if mode not in MODES or not 0<=phase<4 or not 0<=quota<=512:
            raise ValueError('Invalid schedule')
        self.semantic,self.mode,self.phase,self.quota = semantic,mode,phase,quota
        self.delay = Delay(8,mode=='fifo')
        self.pending = None
        self.moves = self.paid = self.switches = 0
        self.by_text,self.sides,self.lags,self.recent = {},{},{},{}
        self.versions,self.routes,self.sealed = {},{},{}
        self.events = dict.fromkeys(('reuse','expand','sleep','wake','freeze'),0)

    def clear_board(self) -> None:
        if self.pending is not None:
            raise ValueError('Unresolved purchase')
        self.delay = Delay(8,self.delay.fifo)

    def observe(self, point: int) -> None:
        self.delay.push(point)

    def active(self, signal: str) -> int:
        if self.mode in ('deep','fifo'):
            return 2
        return self.routes[signal].current if signal in self.routes else 0

    def accept(self, item: tuple[str,str], joint: np.ndarray) -> None:
        """Commit one external calibration without invalidating protected versions."""
        if (self.pending is not None or self.mode=='local' or joint.shape!=(8,2)
                or not np.isfinite(joint).all() or joint.min()<0. or abs(joint.sum()-1.)>1.e-8):
            raise ValueError('Unsafe calibration')
        text,signal = item
        for other in list(self.recent):
            if other[0]==text or other[1]==signal:
                del self.recent[other]
        self.sides[text],self.lags[signal] = joint.sum(0),joint.sum(1)
        self.recent[item] = joint.copy()

    def prior(self, item: tuple[str,str], *, frozen: bool = False) -> np.ndarray:
        text,signal = item
        if frozen and item in self.sealed:
            return self.sealed[item][0].copy()
        if item in self.recent:
            joint = self.recent[item]
        else:
            d = self.sides.get(text) if self.mode!='local' else None
            if d is None:
                p = .5 if self.mode=='uniform' else 1./(1.+exp(-3.*tanh(self.semantic(text).logit/2)))
                d = np.array([p,1.-p])
            l = self.lags.get(signal) if self.mode!='local' else None
            joint = np.outer(np.full(8, .125) if l is None else l,d)
        if self.mode=='static':
            return joint
        # A change may have occurred since the last informative receipt.
        x = .98*joint + .01*joint.sum(1,keepdims=True)
        return .975*x + (.025/8)*x.sum(0,keepdims=True)

    def predict(self, item: tuple, feature: tuple[int,int], frozen: bool = False) -> tuple:
        q = self.prior(item,frozen=frozen)
        level = self.sealed[item][1] if frozen and item in self.sealed else self.active(item[1])
        p = float((q*votes(*feature)[level]).sum())
        return int(p>.5+1.e-12),min(p,1.-p),ALL,2*WIDTHS[level]

    def offer(self, text: str, signal: str, pair: tuple[int,int]) -> Offer:
        if self.pending is not None or not text.strip() or not signal.strip():
            raise ValueError('Unsettled request or empty input')
        item = text,signal
        joint = self.prior(item)
        x = votes(*self.delay.features(pair))
        pre = (joint*x).sum((1,2))
        level = self.active(signal)
        choice = int(pre[level]>.5+1.e-12)
        turn = self.by_text.get(text,(self.phase+len(self.by_text))%4)
        self.by_text[text] = (turn+1)%4
        unsure = min(pre[level],1-pre[level])>.12
        audit = turn==0 and self.mode!='silent'
        buy = bool(unsure or audit)
        if self.mode=='scheduled':
            a = self.moves*self.quota+self.phase*128
            buy = (a+self.quota)//512 > a//512
        if self.mode=='every':
            buy = True
        self.pending = item,x,pre,choice,buy,joint
        return Offer(choice,buy,'reuse' if not buy else 'split' if unsure else 'audit',2*WIDTHS[level])

    def decline(self) -> None:
        if self.pending is None or not self.pending[4]:
            raise ValueError('No outstanding question')
        self.moves += 1
        self.pending = None

    def settle(self, correct: bool | None) -> str:
        if self.pending is None:
            raise ValueError('No offer')
        item,x,pre,choice,buy,joint = self.pending
        if (buy and type(correct) is not bool) or (not buy and correct is not None):
            raise ValueError('Receipt mismatch')
        self.pending = None
        self.moves += 1
        if not buy:
            return 'unpaid'
        self.paid += 1
        y = choice^int(not correct)
        post = joint*(.06+.88*(x[-1] if y else 1.-x[-1]))
        post /= post.sum()
        text,signal = item
        if self.mode!='local':
            for k in list(self.recent):
                if k[0]==text or k[1]==signal:
                    del self.recent[k]
            self.sides[text],self.lags[signal] = post.sum(0),post.sum(1)
        self.recent[item] = post
        event = 'reuse'
        if self.mode not in ('deep','fifo'):
            # The local control cannot reuse a lag posterior. Width management
            # uses the same observable alias as the shared system.
            route = self.routes.setdefault(signal,Contest())
            event = route.settle(pre,y)
        self.events[event] += 1
        level = self.active(signal)
        if post.max()>=.95 and int(post.argmax())//2<WIDTHS[level]:
            code = int(post.argmax())
            if item in self.versions and self.versions[item]!=code:
                self.switches += 1
            self.versions[item] = code
            if item not in self.sealed:
                self.sealed[item] = post.copy(),level
        return 'update' if event in ('reuse','freeze') else event

