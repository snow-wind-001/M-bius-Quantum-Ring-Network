"""E34. Ordinal supervision of a spatial field, with distinct observation operators."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_engine import require
from mqr.studies.loom_engine import Learner
from mqr.studies.reef_engine import CONTACT, DIST, NEAR

KERNEL = np.exp(-DIST[None,:,:]/np.array([1.,2.,5.,10.,20.,40.])[:,None,None])
NORMAL = np.sqrt(KERNEL.sum(2))
AVERAGE = CONTACT/CONTACT.sum(1)[:,None]
COLD = ('cold','full','matched')
D = 50
RIDGE = .1


def features(board,delay) -> np.ndarray:
    """Public [100,50] field. Occupied neighbors remain available to the N operator."""
    require(board.to_play==1 and min(delay.rows)>0 and len(delay.rows)==8,'history')
    s = np.asarray(board.board,float)
    chains = np.zeros((100,4))
    seen = set()
    for p in np.flatnonzero(s):
        if p in seen:
            continue
        group,libs = board._group_and_liberties(board.board,int(p))
        seen.update(group)
        chains[list(group)] = s[p]*np.array([len(libs)==1,len(libs)==2,
                                              min(5,len(libs))/5.,np.log1p(len(group))])
    weighted = KERNEL@s
    frac = weighted/(1.+KERNEL@np.abs(s))
    diffuse = weighted/NORMAL
    propagated = (KERNEL@chains)/NORMAL[:,:,None]
    ids = np.array(delay.rows)-1
    sign = np.array([-1.,1.]*4)
    memory = np.column_stack([KERNEL[j][:,ids[:n]]@sign[:n]/np.sqrt(n)
                              for j in (0,2,4) for n in (1,2,4,8)])
    return np.column_stack((NEAR@s/4.,s,frac.T,diffuse.T,
                            propagated.transpose(1,0,2).reshape(100,-1),.1*memory))


def operator(x: np.ndarray, task: int) -> np.ndarray:
    """Apply one of two public measurement maps to [...,100,d]."""
    require(task in (1,2) and x.shape[-2]==100,'unknown operator')
    return x if task==1 else AVERAGE@x


def prior(d: int) -> np.ndarray:
    return np.eye(1,d,dtype=float).ravel()


def select(source: np.ndarray, current: np.ndarray) -> list:
    """Keep played pair. Seven displaced ranks plus seven from the remaining random order."""
    require(source.shape==current.shape==(32,),'pool size')

    def ranks(x):
        return np.argsort(np.argsort(x,kind='stable'),kind='stable')
    change = np.abs(ranks(source)-ranks(current))
    leaders = (np.argsort(-change[2:],kind='stable')[:7]+2).tolist()
    fill = [v for v in range(2,32) if v not in leaders]
    return [0,1]+leaders+fill[:7]


class Field(Learner):
    """Small shared rank estimate with optional exact source-score constraints."""

    def __init__(self,d: int = D):
        super().__init__()
        self.w = prior(d)
        self.precision = RIDGE*np.eye(d)
        self.rhs = RIDGE*self.w
        self.fixed = np.empty((0,d))
        self.peak = self.size()

    def transition(self,mode: str) -> None:
        if mode in COLD or mode=='copy':
            if mode!='copy':
                self.w = prior(len(self.w))
            self.precision = RIDGE*np.eye(len(self.w))
            self.rhs = RIDGE*self.w
            self.history.clear()
            self.changed = True
        else:
            self.protect(True,enabled=mode!='free')


def proposal(x: np.ndarray,w: np.ndarray,points: list) -> tuple:
    """Take a real action on the first pair before asking for any rank card."""
    margin = float((x[1]-x[0])@w)
    return int(margin>0. or (margin==0. and points[1]<points[0])),margin
