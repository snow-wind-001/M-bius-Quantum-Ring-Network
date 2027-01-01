"""Choose a diagnostic action from legal positions before seeing any private feedback."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.delta_agent import Evidence, Learner, SIZE
from mqr.studies.keel_agent import Offer
from mqr.studies.shore_agent import Skill

METHODS = ('random','menu','active','contrast')


def masks(history: list[int], points: list[int]) -> tuple[np.ndarray,np.ndarray]:
    """Return [pairs, two] coordinates and [pairs, eight] nearer-point votes."""
    if len(history)!=SIZE or not all(0<x<=100 for x in history):
        raise ValueError('Expected eight observations')
    if not 2<=len(points)<=100 or len(set(points))!=len(points) or not all(0<=v<100 for v in points):
        raise ValueError('Need distinct points')
    a = np.array(points)
    q = np.asarray(history)-1
    i,j = np.triu_indices(len(a),1)
    cost = ((a[:,None]%10-q%10)**2+(a[:,None]//10-q//10)**2)*100+a[:,None]
    return np.stack((a[i],a[j]),1),(cost[j]<cost[i]).astype(float)


def entropy(prob: np.ndarray) -> np.ndarray:
    """Binary entropy in nats. The teacher flips the intended bit with probability .06."""
    x = .06+.88*prob
    return -x*np.log(x)-(1-x)*np.log1p(-x)


def distinction(skill: Evidence, votes: np.ndarray) -> np.ndarray:
    """Information about reuse versus novelty, on the prospective noisy preference."""
    if not len(skill.maps):
        return np.zeros((SIZE,len(votes)))
    novel = Evidence.begin([],0)
    novel.wins = skill.wins
    fresh,_,_,b = novel.estimate()
    # Compute the conditional old-only prediction from the E19 mixture.
    merged,w = Skill.posterior(skill)
    mass = w[:-1].sum()
    if mass<1.e-10:
        return np.zeros((SIZE,len(votes)))
    base = Skill.begin([],0)
    base.wins = skill.wins
    old = ((merged-w[-1]*base.posterior()[0])/mass).clip(0.,1.)
    share = mass/(mass+.5*(1.+b)*w[-1])
    p0,p1 = fresh@votes.T,old@votes.T
    return entropy((1-share)*p0+share*p1)-(1-share)*entropy(p0)-share*entropy(p1)


@dataclass(frozen=True)
class Question:
    """Public commitment before the teacher responds."""
    index: int
    pair: tuple[int,int]
    offer: Offer
    hypotheses: int


class Curious(Learner):
    def select(self, name: str, key: np.ndarray, index: int, far: bool, points: list[int],
               method: str, *, feedback: bool = True) -> tuple[int,tuple[int,int],int]:
        if (method not in METHODS or type(feedback) is not bool or type(index) is not int or
                not 0<=index<SIZE or type(far) is not bool or (not feedback and method!='random')):
            raise ValueError('Bad exercise type')
        pairs,votes = masks(self.delay.rows,points)
        self.activate(name,key)
        n,limit = 0,1
        if method!='random':
            limit = len(pairs)
            value = self.read(name)@votes.T
            score = entropy(value)
            if method=='contrast':
                score += distinction(self.book[name],votes)
            # Place the supplied index first in deterministic ties and ignore numerical jitter.
            score = score.round(10)
            if method=='menu':
                n = score[index].argmax()
            else:
                limit *= SIZE
                rows = (index+np.arange(SIZE))%SIZE
                r,n = divmod(int(score[rows].argmax()),len(pairs))
                index = int(rows[r])
        return index,tuple(map(int,pairs[n])),limit

    def ask(self, name: str, key: np.ndarray, index: int, far: bool, points: list[int],
            method: str, *, feedback: bool = True) -> Question:
        index,pair,limit = self.select(name,key,index,far,points,method,feedback=feedback)
        answer = super().offer(name,key,index,far,pair)
        w,i,x,c,_ = self.pending
        self.pending = w,i,x,c,feedback
        return Question(index,pair,Offer(c,feedback,method,answer.candidates),limit)
