"""Post hoc outer bound for every signed three-number readout on one fixed panel."""
from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'results'
SCALE = 1 << 28
GRID = 1 << 17
ERR = 4*GRID
CUT = 34560


def box_test(coeff: np.ndarray, tie: np.ndarray, cutoff: int, budget: int = 60000) -> dict:
    """Bound max correct over any w and any common tie width >=0.

    coeff is the signed right-minus-left difference of dyadically rounded features,
    tie is +1 if the tied choice is correct, -1 otherwise. All nodes use int64.
    A face fixes one weight at +1 or -1; the other two are free in [-1,1].
    """
    assert coeff.ndim==2 and coeff.shape==(len(tie),3)
    assert coeff.dtype==np.int64 and np.abs(coeff).max()<=4*SCALE
    assert tie.dtype==np.int64 and (np.abs(tie)==1).all()
    assert 0<cutoff<=len(tie)
    tie_count = int((tie>0).sum())
    if tie_count >= cutoff:
        return dict(status='witness',lower=tie_count,upper=len(tie),nodes=0)
    best,upper,nodes = tie_count,tie_count,0
    for axis,sign in product(range(3),(-1,1)):
        other = [j for j in range(3) if j!=axis]
        slopes = np.ascontiguousarray(np.stack((coeff[:,other[0]],coeff[:,other[1]],tie*SCALE)))
        center = coeff[:,axis]*(sign*GRID)+slopes[2]*(8*GRID)
        stack = [(0,slopes,center,(GRID,GRID,8*GRID),(0,0,8*GRID))]
        while stack:
            known,s,c,r,loc = stack.pop()
            nodes += 1
            radius = np.abs(s[0])*r[0]+np.abs(s[1])*r[1]+SCALE*r[2]+ERR
            possible = c+radius>=0
            cap = known+int(possible.sum())
            lower = known+int((c>ERR).sum())
            best = max(best,lower)
            if best>=cutoff:
                return dict(status='witness',lower=best,upper=len(tie),nodes=nodes,
                            axis=axis,sign=sign,coordinates=list(loc))
            if cap<cutoff:
                upper = max(upper,cap)
                continue
            if nodes>=budget or max(r)<=1:
                return dict(status='open',lower=best,upper=len(tie),nodes=nodes)
            sure = c>radius
            keep = possible & ~sure
            known += int(sure.sum())
            if not keep.all():
                s = np.ascontiguousarray(s[:,keep])
                c = c[keep]
            # Halve the coordinate that causes the largest mean interval width.
            scale = [int(np.abs(s[k]).sum())*r[k] if r[k]>1 else -1 for k in range(3)]
            k = int(np.argmax(scale))
            rr = list(r)
            rr[k] //= 2
            for direction in (-1,1):
                step = direction*rr[k]
                point = list(loc)
                point[k] += step
                stack.append((known,s,c+s[k]*step,tuple(rr),tuple(point)))
    assert best <= upper < cutoff
    return dict(status='below',lower=best,upper=upper,nodes=nodes)


def problems(part: str) -> tuple:
    """Rebuild neighborhood means and integer teacher labels independently."""
    rows = json.loads((DATA/f'quay44_{part}.json').read_bytes())['panels']
    points = np.array([r['points'] for r in rows])
    ops = np.zeros((3,100,100),np.int64)
    for p in range(100):
        for k in range(3):
            cells = [q for q in range(100) if (p//10-q//10)**2+(p%10-q%10)**2==k]
            ops[k,p,cells] = 12//len(cells)

    def field(maps):
        x = maps.copy()
        x[:,1:] = x[:,:1]-x[:,1:]
        return np.stack([(x[:,t]@ops[s].T)[np.arange(360)[:,None],points]
                         for t,s in product(range(3),repeat=2)])
    target = field(np.array([r['ownership'] for r in rows],np.int64))
    with np.load(DATA/'quay44_score.npz',allow_pickle=False) as z:
        x = field(z[part+'_more_scores'].astype(float))/12.
        correct = z[part+'_more_correct']
    assert np.abs(x).max()<=2
    a,b = np.triu_indices(16,1)
    tied = points[:,b]<points[:,a]
    teacher = target[:,:,b]-target[:,:,a]
    y = np.where(teacher==0,tied,teacher>0)
    natural = x[:,:,b]-x[:,:,a]
    pred = np.where(np.abs(natural)<=1.e-12,tied,natural>0.)
    np.testing.assert_array_equal((pred==y).reshape(9,120,-1).sum(-1),correct)
    quantized = np.rint(x*SCALE).astype(np.int64)
    gaps = quantized[:,:,b]-quantized[:,:,a]
    return gaps,teacher,tied,correct.sum(-1)


def solve(part: str = 'online') -> list:
    gaps,truth,tied,correct = problems(part)
    out = []
    for scope,axis,explicit,side in product(range(3),range(2),range(3),(1,-1)):
        label = 3+scope
        indexes = [j*3+explicit if axis==0 else 3*explicit+j for j in range(3)]
        right = np.where(truth[label]==0,tied,side*truth[label]>0)
        sign = np.where(right,1,-1).reshape(-1)
        features = np.ascontiguousarray(gaps[indexes].reshape(3,-1).T*sign[:,None])
        tie = np.where(tied==right,1,-1).reshape(-1)
        result = box_test(features,tie,CUT)
        assert result['upper']>=correct[label] or label not in indexes or side<0
        out.append(dict(scope=scope,axis=axis,explicit=explicit,side=side,
                        original=int(correct[label]),**result))
        print(part,scope,axis,explicit,side,result,flush=True)
    return out


if __name__=='__main__':
    files = [Path(__file__),DATA/'quay44_online.json',DATA/'quay44_score.npz']
    out = DATA/'quay44_bound.json'
    data = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                scale=SCALE,grid=GRID,cut=CUT,online=solve())
    if out.exists():
        assert data==json.loads(out.read_bytes())
    else:
        with out.open('x') as f:
            json.dump(data,f,indent=1,allow_nan=False)
