"""Exhaustive permanent, constrained deployment and adaptive likelihood-ratio checks."""
from __future__ import annotations

from itertools import permutations
import json
from math import factorial
from pathlib import Path

import numpy as np

from mqr.studies.delta_agent import GAIN, PERM_SCALE, THRESHOLD, permutation, new_task
from mqr.studies.delta_teach import masks
from mqr.studies.keel_agent import distances
from mqr.studies.sound_agent import ballots

DEST = Path(__file__).resolve().parent/'results/delta_verify.json'


def brute() -> dict:
    states = np.array(list(permutations(range(8))))
    rng = np.random.default_rng(20971)
    mass_error,marginal_error = 0.,0.
    for sharp in (0.,1.,3.,6.,10.):
        for _ in range(4):
            m = rng.normal(size=(8,8))*sharp
            y = np.exp(m-m.max(1,keepdims=True))
            y /= y.sum(1,keepdims=True)
            z = y[np.arange(8),states].prod(1)
            expected = np.stack([np.bincount(row,z,minlength=8)/z.sum() for row in states.T])
            b,post = permutation(y)
            mass_error = max(mass_error,abs(b/z.sum()-1))
            marginal_error = max(marginal_error,float(abs(post-expected).max()))
    if max(mass_error,marginal_error)>1.e-11:
        raise AssertionError('Assignment posterior')
    return dict(assignments=factorial(8),trials=20,mass_relative=mass_error,marginal_absolute=marginal_error)


def search_check() -> dict:
    rng = np.random.default_rng(20107)
    count = 0
    for _ in range(128):
        points = rng.choice(100,20,replace=False).tolist()
        past = [x+1 for x in points[:8]]
        pairs,votes = masks(past,points[8:])
        for pair,mask in zip(pairs,votes,strict=True):
            _,picks = distances(past,tuple(map(int,pair)))
            row = ballots(picks,8)
            if not np.array_equal(mask,row[::2]) or not np.array_equal(1-mask,row[1::2]):
                raise AssertionError('Query prediction differs from deployed vote')
            count += 1
    return dict(menus=128,pairs=count,labels=count*16)


def tree(depth: int = 10) -> dict:
    """Adaptive legal vote masks and reply branches. Parent proposals fixed before all labels."""
    options = [0,11,22,33,44,55,66,77,88,99,92,36]
    _,votes = masks([3,4,25,12,27,34,73,86],options)
    task = new_task([('known',np.arange(8))],2,'guard')
    sums = np.zeros((depth+1,3))
    crossed = np.zeros(2)
    residual = 0.
    count = 0
    def descend(t: int, probs: np.ndarray, opened: bool) -> None:
        nonlocal count,residual
        count += 1
        m,_,ratio,b = task.estimate()
        f = np.exp(GAIN*(task.wins-task.wins.max(1,keepdims=True)))
        f /= f.sum(1,keepdims=True)
        _,perm = permutation(f)
        prior = .08/8+.92*np.eye(8)
        old = f*prior
        old /= old.sum(1,keepdims=True)
        gt = float(probs[2]/max(probs[:2]))
        residual = max(residual,abs(ratio-gt)/max(1.,gt),abs(b-probs[1]/probs[0])/max(1.,b))
        if not opened and ratio>=THRESHOLD:
            crossed[:] += probs[:2]
            opened = True
        sums[t] += probs
        if t==depth:
            return
        # Prefer uncertainty, using a single old-proposal witness to resolve ties.
        candidates = m@votes.T
        witness = old@votes.T
        pick = np.argmin(abs(candidates-.5)-.08*abs(witness-.5))
        row,index = divmod(int(pick),len(votes))
        x = votes[index]
        chances = .06+.88*np.array([f[row]@x,perm[row]@x,old[row]@x])
        for y in (0,1):
            task.wins[row] += x==y
            descend(t+1,probs*(chances if y else 1.-chances),opened)
            task.wins[row] -= x==y
    descend(0,np.ones(3),False)
    if residual>1.e-10 or abs(sums-1).max()>1.e-10 or crossed.max()>1./THRESHOLD+1.e-10:
        raise AssertionError('Sequential evidence')
    return dict(nodes=count,depth=depth,residual=float(residual),normalization=float(abs(sums-1).max()),
                ever=crossed.tolist(),upper=1./THRESHOLD,scale=PERM_SCALE)


def verify() -> dict:
    return dict(permutation=brute(),queries=search_check(),tree=tree())


if __name__=='__main__':
    data = verify()
    DEST.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data)
