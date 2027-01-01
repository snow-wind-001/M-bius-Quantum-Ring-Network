"""Transactional competition over two learned distributions, with isolated shadow updates."""
from __future__ import annotations

from copy import deepcopy
import numpy as np

from mqr.studies.estuary38_student import (
    HYP,K,L,R,PRICE,Student,comparison,likelihood,require,
)


class Council:
    """A candidate owns its own guards and posterior. Never overwrite a losing incumbent."""

    def __init__(self, trained: Student):
        require(trained.key is None and trained.mode=='bank','sealed bank required')
        self.banks = [trained]
        self.active = 0
        self.routes = {k:0 for k in trained.book.keys}
        self.key = None
        self.peak = self.memory()

    def memory(self) -> int:
        size = sum(s.memory() for s in self.banks)
        if self.key is not None:
            size += sum(s.memory() for s in self.candidates)
            size += sum(x.nbytes for x in (self.log_mass,self.log_skill,self.cost))
        self.peak = max(getattr(self,'peak',0),size)
        return size

    def begin(self,key: tuple) -> None:
        require(self.key is None and key not in self.routes,'active or used key')
        self.key = key
        self.candidates = deepcopy(self.banks)
        new = len(self.banks)<2
        if new:
            self.candidates.append(Student('bank',self.banks[0].book.direct))
        for s in self.candidates:
            s.begin(key)
        self.log_mass = np.log(np.where(np.arange(2)==self.active,.75,.25))
        self.cost = np.where(np.arange(2)==self.active,0.,.75 if new else .15)
        self.log_skill = np.zeros(2)
        self.memory()

    def posterior(self) -> np.ndarray:
        weights = np.exp(self.log_mass-self.log_mass.max())
        return (weights/weights.sum()) @ np.stack([s.p @ s.cond for s in self.candidates])

    def mean(self) -> np.ndarray:
        return self.posterior() @ HYP if self.candidates[0].cards else np.zeros(3)

    def recall(self,key: tuple) -> np.ndarray:
        k = self.routes[key]
        return np.zeros(3) if k<0 else self.banks[k].recall(key)

    def choose(self,x: np.ndarray,pts: list,review: tuple | None=None) -> tuple:
        if review is not None:
            return [0,1],comparison(x,self.recall(review),pts,0,1),False,0.
        belief = self.posterior()
        like = likelihood(x[R]-x[L])
        r = like @ belief
        cross = (like*belief) @ (HYP-belief@HYP)
        gains = (cross*cross).sum(1)/np.maximum(r*(1.-r),1.e-14)
        best = int(np.argmax(np.round(gains,11)))
        gain = float(gains[best])
        buy = gain>=PRICE
        i,j = (int(L[best]),int(R[best])) if buy else (0,1)
        return [i,j],comparison(x,self.mean(),pts,i,j),buy,gain

    def update(self,delta: np.ndarray,bit: int) -> list:
        before = self.mean()
        like = likelihood((2*bit-1)*delta)
        logp = np.log([s.p @ s.cond @ like for s in self.candidates])
        changes = [s.update(delta,bit) for s in self.candidates]
        self.log_mass += logp
        self.log_skill += logp+np.log(2.)
        self.memory()
        return [float(np.linalg.norm(self.mean()-before)),float(sum(v[1] for v in changes)),
                sum(v[2]!=0 for v in changes)]

    def seal(self) -> dict:
        require(self.key is not None,'no lesson')
        net = self.log_skill-self.cost
        k = int(np.argmax(net))
        summary = dict(active=self.active,skill=self.log_skill.tolist(),fee=self.cost.tolist(),
                       alternatives=[s.mean().tolist() for s in self.candidates],
                       trained=len(self.candidates[0].cards)*len(self.candidates))
        if net[k]<=0.:
            choice = 'freeze'
            k = -1
        else:
            selected = self.candidates[k]
            selected.seal()
            a,b = selected.book.constraints()
            require(np.min(a@selected.p-b,initial=0.)>=-1.e-8,'unsafe promotion')
            self.memory()
            if k==len(self.banks):
                choice = 'grow'
                self.banks.append(selected)
            else:
                choice = 'reuse' if k==self.active else 'wake'
                self.banks[k] = selected
            self.active = k
        self.routes[self.key] = k
        self.key = None
        del self.candidates,self.log_skill,self.log_mass,self.cost
        return dict(**summary,choice=choice,route=k,number=len(self.banks))
