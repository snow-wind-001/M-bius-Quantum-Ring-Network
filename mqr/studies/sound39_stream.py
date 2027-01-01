"""Sequential prediction competition. Evidence is logged before either candidate can fit."""
from __future__ import annotations

import numpy as np

from mqr.studies.estuary38_general import SCALE
from mqr.studies.estuary38_student import likelihood, require
from mqr.studies.sound39_life import Registry, linear
from mqr.studies.sound39_student import transform


def conservative(log_scores: np.ndarray) -> float:
    require(len(log_scores)>0 and np.isfinite(log_scores).all(),'empty scores')
    penalty = np.sqrt(len(log_scores))*log_scores.std(ddof=1)*.5 if len(log_scores)>1 else 0.
    return float(log_scores.sum()-penalty)


def winner(prob: np.ndarray, bits: np.ndarray, active: int, creating: bool) -> tuple:
    """[candidates,purchases]. Do not assign a knowledge bank to an unsupported task."""
    require(prob.ndim==2 and len(prob) in (1,2) and bits.shape==(prob.shape[1],)
            and np.isin(bits,[0,1]).all() and 0<=active<len(prob),'receipts')
    scores = np.log(2.*np.where(bits,prob,1.-prob).clip(1.e-12,1.))
    net = [conservative(row) for row in scores]
    relative = None
    if len(scores)==2:
        fee = .30 if creating else .05
        challenger = 1-active
        relative = conservative(scores[challenger]-scores[active])-fee
        if relative>0. and net[challenger]>fee:
            return challenger,net,relative
    return (active if net[active]>1.e-10 else -1),net,relative


class Sequential(Registry):
    """Candidate probabilities are frozen before the model plays and obtains the label."""

    def memory(self) -> int:
        size = super().memory()
        if hasattr(self,'prob'):
            size += self.prob.nbytes+self.bits.nbytes
            if self.pending is not None:
                size += self.pending.nbytes
        self.peak = max(self.peak,size)
        return size

    def begin(self,key: tuple) -> None:
        require(self.policy in ('one','grow','two'),'stream policy')
        super().begin(key)
        self.prob = np.zeros((len(self.shadows),16))
        self.bits = np.zeros(16,dtype=np.int8)
        self.t = 0
        self.pending = None
        self.memory()

    def choose(self,x: np.ndarray,pts: list,review: tuple | None=None) -> tuple:
        if review is not None:
            return super().choose(x,pts,review)
        require(self.pending is None and self.t<16,'pending prediction')
        move = super().choose(x,pts)
        if move[2]:
            i,j = move[0]
            self.pending = x[j]-x[i]
            for k,s in enumerate(self.shadows):
                d = transform(self.pending,s.maps[self.key])*SCALE
                self.prob[k,self.t] = s.p@s.cond@likelihood(d)
            self.memory()
        return move

    def update(self,delta: np.ndarray,bit: int) -> list:
        require(self.pending is not None and np.array_equal(delta,self.pending),'mismatched question')
        step = super().update(delta,bit)
        self.bits[self.t] = bit
        self.t += 1
        self.pending = None
        return step

    def commit(self,questions=None,answers=None) -> dict:
        require(questions is None and answers is None and self.pending is None,'no extra labels')
        active = self.active
        vectors = np.stack([linear(s) for s in self.shadows])
        prob = self.prob[:,:self.t]
        k,scores,gain = winner(prob,self.bits[:self.t],active,len(self.banks)==1)
        row = dict(active=active,alternatives=vectors.tolist(),fees=0,scores=scores,gain=gain,
                   predictions=prob.tolist(),fits=len(self.shadows)*self.t)
        del self.prob,self.bits
        if k<0:
            self.local.add(self.key,vectors[active])
            choice = 'freeze'
        else:
            selected = self.shadows[k]
            selected.seal()
            a,b = selected.book.constraints()
            require(np.min(a@selected.p-b,initial=0.)>=-1.e-8,'unsafe promotion')
            self.memory()
            if k==len(self.banks):
                self.banks.append(selected)
                choice = 'grow'
            else:
                self.banks[k] = selected
                choice = 'reuse' if k==active else 'wake'
            self.active = k
        self.route[self.key] = k
        self.key = None
        del self.shadows
        self.memory()
        return dict(**row,choice=choice,index=k,count=len(self.banks))
