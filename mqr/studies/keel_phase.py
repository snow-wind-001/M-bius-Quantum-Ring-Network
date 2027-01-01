"""E16. Exact action-equivalence classes and counterexamples to stale operation priors."""
from __future__ import annotations

import numpy as np

from mqr.studies.keel_order import MAPS, PROFILES


def equivalence() -> tuple[np.ndarray,list[int]]:
    """Refine all 24x6x4 states until one extra symbol cannot split any class."""
    # Product state: region assignment, readout, location of the marked object.
    i,j,k = np.indices((len(MAPS),len(PROFILES),4))
    group = (PROFILES[j,k]>0).astype(int)
    trajectory = [int(group.max())+1]
    while True:
        signature = [group]
        for token in range(4):
            a = MAPS[i,token]
            b = (a+1)%4
            loc = np.where(k==a,b,np.where(k==b,a,k))
            signature.append(group[i,j,loc])
        rows = np.stack(signature,-1).reshape(-1,len(signature))
        _,ids = np.unique(rows,axis=0,return_inverse=True)
        old = trajectory[-1]
        trajectory.append(int(ids.max())+1)
        group = ids.reshape(i.shape)
        if trajectory[-1]==old:
            return group[:,:,0],trajectory


CLASS,TRACE = equivalence()
STRATEGIES = ('cold','sticky','one','safe')


def unique(mask: np.ndarray) -> bool:
    """All consistent pairs give the same action on every finite word."""
    classes = CLASS[mask]
    return len(classes)>0 and np.all(classes==classes[0]).item()


class Revision:
    """Use the previous map family as a preference, always filter the full shadow bank."""
    def __init__(self, policy: str):
        if policy not in STRATEGIES:
            raise ValueError(policy)
        self.policy = policy
        self.archive = []
        self.focus = None
        self.pending = None

    def begin(self) -> None:
        if self.focus is not None:
            raise ValueError('Task already open')
        self.full = np.ones_like(CLASS,dtype=bool)
        self.focus = self.full.copy()
        if self.archive and self.policy!='cold':
            self.focus &= self.archive[-1].any(1)[:,None]
        self.tests = 0
        self.reset = False

    def offer(self, scores: np.ndarray) -> tuple[np.ndarray,int | None]:
        if self.focus is None or self.pending is not None:
            raise ValueError('Invalid offer')
        ballot = scores[:,self.focus].sum(1)
        actions = np.where(ballot>=0,1,-1)
        ask = None
        if not unique(self.focus):
            idx = int(np.argmin(np.abs(ballot)))
            if abs(ballot[idx]) < self.focus.sum():
                ask = idx
        elif not unique(self.full) and (self.policy=='safe' or self.policy=='one' and self.tests<1):
            disagree = (scores[:,self.full]!=actions[:,None]).sum(1)
            idx = int(np.argmax(disagree))
            if disagree[idx]:
                ask = idx
                self.tests += 1
        if ask is not None:
            self.pending = (int(actions[ask]),scores[ask].copy())
        return actions,ask

    def settle(self, correct: bool) -> None:
        if self.pending is None or type(correct) is not bool:
            raise ValueError('Unexpected settlement')
        a,score = self.pending
        good = score==(a if correct else -a)
        if not (self.full & good).any():
            raise ArithmeticError('Outside the deterministic hypothesis set')
        self.full &= good
        self.focus &= good
        if not self.focus.any():
            self.focus = self.full.copy()
            self.reset = True
        self.pending = None

    def seal(self) -> None:
        if self.focus is None or self.pending is not None:
            raise ValueError('No resolved task')
        locked = self.focus.copy()
        locked.setflags(write=False)
        self.archive.append(locked)
        self.focus = None
