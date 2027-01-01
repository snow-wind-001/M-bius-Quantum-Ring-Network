"""Online transfer using learned signed axes with a second, isotropic estimator."""
from __future__ import annotations

from math import exp, log
import numpy as np

from mqr.studies.loom_filter import D, WIDTH, Posterior, unit

ARMS = ('mix','reset','always','numeric','tactic','sensor','matched','queue','full','coldfull')


def probability(log_odds: float) -> float:
    if log_odds < 0:
        a = exp(log_odds)
        return a/(1+a)
    return 1/(1+exp(-log_odds))


def transport(rows: list) -> np.ndarray:
    """Principal axis and a positive isotropic floor, with trace six even for repeated signs."""
    if not rows:
        return np.eye(WIDTH)
    normalized = np.stack([unit(v) for v in rows if np.linalg.norm(v)>1.e-11]) if any(
        np.linalg.norm(v)>1.e-11 for v in rows) else np.empty((0,WIDTH))
    n = len(normalized)
    if not n:
        return np.eye(WIDTH)
    gram = normalized.T @ normalized / n
    eigen, basis = np.linalg.eigh(gram)
    if eigen[-1]-eigen[-2] < 1.e-9:
        return np.eye(WIDTH)
    v = basis[:,-1]
    alpha = .9*n/(n+.5)
    return (1-alpha)*np.eye(WIDTH) + (WIDTH*alpha)*np.outer(v,v)


class Mix:
    """Frozen keys store 12-D directions. The current key holds two live Gaussian updates."""

    def __init__(self, mode: str, channels):
        if mode not in ARMS:
            raise ValueError('Unknown estimator')
        self.mode = mode
        self.channels = channels
        self.saved = {}
        self.live = self.key = self.pending = None
        self.paid = self.turn = self.actions = 0
        self.loss = np.zeros(3)
        self.log_ratio = 0.
        self.transfer = []

    @property
    def weight(self) -> float:
        if self.mode in ('reset','coldfull'):
            return 0.
        if self.mode in ('always','sensor'):
            return 1.
        return probability(self.log_ratio)

    @property
    def w(self) -> np.ndarray:
        if self.live is None:
            return self.saved[self.key]
        g = self.weight
        return (1-g)*unit(self.live[0].m) + g*unit(self.live[1].m)

    def prior(self, key: tuple) -> tuple:
        c, sizes = np.eye(D), []
        for j in (0,1):
            sl = slice(j*WIDTH,(j+1)*WIDTH)
            reference = self.channels[key[j]]
            skip = self.mode in ('reset','coldfull') or (self.mode=='numeric' and j==0) or (
                    self.mode=='tactic' and j==1)
            if skip or reference < 0:
                rows = []
            elif self.mode=='sensor':
                rows = [np.eye(WIDTH)[reference]]
            else:
                rows = [v[sl] for p,v in self.saved.items() if self.channels[p[j]]==reference]
            c[sl,sl] = transport(rows)
            sizes.append(len(rows))
        return c,sizes

    def listen(self, key: tuple) -> bool:
        if self.pending is not None:
            raise ValueError('Outstanding purchase')
        if key!=self.key:
            if self.live is not None and self.live[0].n:
                self.saved[self.key] = self.w.copy()
                self.saved[self.key].setflags(write=False)
            self.key = key
            self.turn = 0
            if key in self.saved:
                self.live = None
            else:
                c,counts = self.prior(key)
                self.transfer.append([self.weight,*counts])
                self.live = (Posterior(np.eye(D)),Posterior(c))
        return self.live is not None

    def propose(self, key: tuple, delta: np.ndarray, selected: bool | None = None) -> tuple:
        if delta.shape!=(D,) or not np.isfinite(delta).all():
            raise ValueError('Expected a finite feature difference')
        active = self.listen(key)
        x = unit(delta)
        if active:
            a,b = self.live
            g = self.weight
            left, right = float(unit(a.m)@x),float(unit(b.m)@x)
            score = (1-g)*left + g*right
            za,zb = a.decide(x),b.decide(x)
            margin = abs((1-g)*(2*za[0]-1)*za[1]+g*(2*zb[0]-1)*zb[1])
            ask = self.mode in ('full','coldfull') or self.turn<4 or margin<=1.25
            if self.mode=='matched':
                if type(selected) is not bool:
                    raise ValueError('Missing quota')
                ask = selected
            probs = .5+.47*np.array((left,right,score))
        else:
            score = float(self.w @ x)
            probs, ask, margin = None, False, None
        choice = int(score>0.)
        self.pending = (choice,x,bool(ask),probs)
        return choice,bool(ask),margin

    def settle(self, correct: bool | None) -> float:
        if self.pending is None:
            raise ValueError('No question')
        choice,x,ask,probs = self.pending
        if (ask and type(correct) is not bool) or (not ask and correct is not None):
            raise ValueError('Feedback contract')
        step = 0.
        if ask:
            y = choice if correct else 1-choice
            before = self.w
            self.loss -= np.log(probs if y else 1.-probs)
            self.log_ratio = float(self.loss[0]-self.loss[1])
            for student in self.live:
                student.update(x,y)
            step = float(np.linalg.norm(self.w-before))
            self.paid += 1
            if self.mode not in ('reset','coldfull','always','sensor'):
                if self.loss[2] > min(self.loss[:2])+log(2)+1.e-9:
                    raise ArithmeticError('Mixture bound')
        self.turn += 1
        self.actions += 1
        self.pending = None
        return step
