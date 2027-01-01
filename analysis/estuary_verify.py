"""Independent joint orientation, permutation and contaminated-map posterior checks."""
from itertools import permutations
import json

import numpy as np

from mqr.studies.estuary_agent import Lesson, CoupledLesson
from analysis.sail_summary import DATA

OUT = DATA/'estuary_verify.json'


def brute(t: Lesson, events: list) -> tuple:
    """Direct likelihood contraction. Explicitly enumerate the 8! assignments by sign."""
    j = np.arange(8)
    labels = np.array(list(permutations(range(8))))
    signed,address = np.zeros((8,8)),np.zeros((8,8))
    paths = np.zeros(len(t.maps))
    prob,total = 0.,0.
    for sign in (1,-1):
        score = 1./(1.+np.exp(-sign*t.raw))
        likelihood = np.ones((8,8))
        for row,vote,y in events:
            likelihood[row] *= np.where((vote==y)==(sign==1),.94,.06)
        weight = likelihood[j,labels].prod(1)/len(labels)
        proposal = np.array([np.bincount(x,weight,minlength=8) for x in labels.T])
        free = likelihood/likelihood.sum(1,keepdims=True)*likelihood.mean(1).prod()
        joint = (1.-t.share)*(free+proposal)/2
        eps = [.0,.16] if isinstance(t,CoupledLesson) else [.08]
        for k,guess in enumerate(t.maps):
            for e in eps:
                model = likelihood*(e/8.+(1.-e)*(np.arange(8)==guess[:,None]))
                m = t.prior[k]*t.share*model.sum(1).prod()/len(eps)
                joint += m*model/model.sum(1,keepdims=True)
                paths[k] += m*score
        joint *= score
        address += joint
        signed += sign*joint
        if sign==1:
            prob = joint[0].sum()
        total += joint[0].sum()
    return address/total,signed/total,prob/total,paths/total,total


def test_case(cls, seed: int) -> dict:
    r = np.random.default_rng(seed)
    base = [(str(i),r.permutation(8)) for i in range(3)]
    t = cls('q',-.8,base,{'0':2.},.61)
    events = [(int(r.integers(8)),r.integers(2,size=8).astype(bool),int(r.integers(2))) for _ in range(19)]
    value = 0.
    for row,votes,y in events:
        t.counts,t.state,logp,_ = t.propose(row,votes,y)
        t.paid += 1
        value += logp
    target = brute(t,events)
    s = t.state
    return dict(error=max(float(np.max(abs(a-b))) for a,b in zip(
                    (s.address,s.signed,s.positive,s.paths),target[:-1],strict=True)),
                likelihood=abs(float(np.log(target[-1]))-value))


def main() -> None:
    stats = {}
    for cls in (Lesson,CoupledLesson):
        data = [test_case(cls,seed) for seed in range(210,218)]
        stats[cls.__name__] = {k:max(d[k] for d in data) for k in data[0]}
        if max(stats[cls.__name__].values())>1.e-11:
            raise ArithmeticError('Joint posterior check failed')
    OUT.write_text(json.dumps(stats,indent=1)+'\n')


if __name__=='__main__':
    main()
