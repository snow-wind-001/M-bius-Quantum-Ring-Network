"""A shared posterior over both axis and concentration. Recalls retain half their sealed value."""
from __future__ import annotations

import numpy as np

from mqr.studies.estuary38_student import (
    ANGLE,AXIS,Book,CONDITIONAL,HYP,K,L,PRICE,R,Student,require,
)


def family(concentration: float) -> np.ndarray:
    density = np.exp(concentration*np.cos(2*(AXIS[:,None]-ANGLE[None,:])))
    raw = np.repeat(density,2,axis=1)
    return raw/raw.sum(1,keepdims=True)


CONTRACT = np.vstack([family(7.),family(.6)])
FIXED = np.vstack([CONDITIONAL,CONDITIONAL])
SCALE = np.array([1.,1.,2.])


class ParallelBook:
    """Two synchronized orthogonal packet banks with a single protected action per lesson."""

    def __init__(self, direct: bool):
        self.groups = [Book(direct),Book(direct)]
        self.keys = self.groups[0].keys

    @property
    def blocks(self) -> list:
        return [b for g in self.groups for b in g.blocks]

    def add(self, key: tuple, matrix: np.ndarray, row: np.ndarray, bound: float) -> None:
        require(matrix.shape==(2*K,3) and np.isfinite(matrix).all(),'branch dimensions')
        for g,m in zip(self.groups,np.split(matrix,2),strict=True):
            g.add(key,m,row,bound)

    def read(self, key: tuple) -> tuple:
        a,row,b = self.groups[0].read(key)
        c,other,d = self.groups[1].read(key)
        require(abs(b-d)<1.e-9 and np.max(abs(row-other))<1.e-9,'inconsistent anchors')
        return np.vstack([a,c]),row,b

    def constraints(self) -> tuple:
        a,b = self.groups[0].constraints()
        c,d = self.groups[1].constraints()
        require(np.array_equal(b,d),'branches out of sync')
        return np.hstack((a,c)),b


class Adaptive(Student):
    """Public inputs are the original three features. Scale the third inside the learner."""

    def __init__(self,mode: str='bank',direct: bool=False):
        require(mode in ('bank','solo','free','fixed','now','no_field'),'invalid model')
        self.mode = mode
        self.p = np.full(2*K,1./(2*K))
        self.book = ParallelBook(direct)
        self.key = None
        self.peak = 0

    def begin(self,key: tuple) -> None:
        require(self.key is None and key not in self.book.keys,'new key needed')
        self.key = key
        self.cond = (FIXED if self.mode=='fixed' else CONTRACT).copy()
        if self.mode=='solo':
            self.p = np.full(2*K,1./(2*K))
        self.a,self.b = self.book.constraints()
        if self.mode in ('free','solo'):
            self.a,self.b = np.empty((0,2*K)),np.empty(0)
        self.cards = []
        self.memory()

    def choose(self,x: np.ndarray,pts: list,review: tuple | None=None) -> tuple:
        data = x*SCALE
        order,gain,buy = 0,0.,False
        if review is None:
            values = self.gain(data)
            best = int(np.argmax(np.round(values,11)))
            gain = float(values[best])
            buy = gain>=PRICE
            if buy:
                order = best
            w = self.mean()
        else:
            w = self.recall(review)
        i,j = int(L[order]),int(R[order])
        return [i,j],int((data[j]-data[i])@w>1.e-12),buy,gain

    def update(self,delta: np.ndarray,bit: int) -> list:
        return super().update(delta*SCALE,bit)

    def seal(self) -> float:
        require(self.key is not None,'unopened')
        w = self.mean()
        mix = 0. if self.mode=='solo' or not self.cards else .5
        matrix = mix*(self.cond @ HYP)+(1.-mix)*w
        passed = [(a@w,a) for a in self.cards if a@w>1.e-8]
        margin,row = min(passed,key=lambda item:item[0]) if passed else (0.,np.zeros(3))
        self.book.add(self.key,matrix,row,float(.5*margin))
        self.memory()
        self.key = None
        del self.a,self.b,self.cond,self.cards
        return float(margin)
