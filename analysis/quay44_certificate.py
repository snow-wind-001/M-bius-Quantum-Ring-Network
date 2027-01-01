"""E44. Exact dyadic map inputs, two-dimensional weight cells and a common-width sweep."""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent/'results'
PANEL = DATA/'quay44_online.json'
MAPS = DATA/'quay44_score.npz'
RESULT = DATA/'quay44_certificate.json'
UNIT = 1 << 37
DEN = 12*UNIT
GRID = 1 << 16
NOISE = 1 << 30
BINS = 1 << 13
STEP = DEN*GRID//BINS
CUT = 34560


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def courses() -> tuple:
    """Use only axial/diagonal offsets and integer sums on exact binary64 inputs."""
    panels = json.loads(PANEL.read_bytes())['panels']
    points = np.asarray([r['points'] for r in panels])
    raw = np.asarray([r['ownership'] for r in panels],np.int64)
    with np.load(MAPS,allow_pickle=False) as saved:
        known = saved['online_more_correct']
        x = saved['online_more_scores']
        require(x.dtype==np.float64 and x.shape==raw.shape==(360,3,100),'shape')
        require(np.isfinite(x).all() and np.abs(x).max()<=1 and np.abs(raw).max()<=1000000,'ranges')
        dyadic = (UNIT*x).astype(np.int64)
        require(np.array_equal(dyadic/UNIT,x),'dyadic inputs')
    offsets = (((0,0),), ((0,1),(1,0),(0,-1),(-1,0)), ((-1,-1),(1,-1),(-1,1),(1,1)))
    a,b = np.array(list(combinations(range(16),2))).T

    def rebuild(v):
        grid = np.empty((3,3,len(v),100),np.int64)
        for s,neighborhood in enumerate(offsets):
            for pos in range(100):
                i,j = divmod(pos,10)
                indexes = [(i+k)*10+j+l for k,l in neighborhood if 0<=i+k<10 and 0<=j+l<10]
                aggregate = v[:,:,indexes].sum(2)*(12//len(indexes))
                grid[0,s,:,pos] = aggregate[:,0]
                grid[1:,s,:,pos] = (aggregate[:,:1]-aggregate[:,1:]).T
        table = grid[:,:,np.arange(len(v))[:,None],points]
        delta = table[:,:,:,b]-table[:,:,:,a]
        return delta.reshape(3,3,-1)

    features = rebuild(dyadic)
    labels = rebuild(raw)
    require(np.all(labels!=0),'expected no tied labels in online panel')
    ties = (points[:,b]<points[:,a]).ravel()
    predicted = np.where(abs(features)<=DEN*1.e-12,ties,features>0)
    counts = (predicted==(labels>0)).reshape(9,120,360).sum(2)
    np.testing.assert_array_equal(counts,known)
    return features,labels[1],ties


def sweep(upper: np.ndarray, split: int) -> int:
    """Correct ties are first. Relax the threshold into buckets of width 1/BINS."""
    starts = np.maximum(-upper[:split],0)//STEP
    stops = np.maximum(upper[split:]//STEP+1,0)
    n = max(starts.max(),stops.max())+1
    events = np.bincount(starts,minlength=n)-np.bincount(stops,minlength=n)
    return int(events.cumsum().max())+len(upper)-split


def certificate(x: np.ndarray, y: np.ndarray, ties: np.ndarray) -> dict:
    """Cover six square faces by quadtrees. No signed triple is excluded."""
    require(x.shape==(3,len(y)) and x.dtype==np.int64 and np.abs(x).max()<=4*DEN,'features')
    h = ties==y
    split = int(h.sum())
    require(0<split<CUT,'w=0')
    perm = np.r_[np.flatnonzero(h),np.flatnonzero(~h)]
    rows = np.ascontiguousarray((x*np.where(y,1,-1))[...,perm])
    worst,depth,nodes = split,0,0
    for axis in range(3):
        a,b = rows[(axis+1)%3],rows[(axis+2)%3]
        magnitude = abs(a)+abs(b)
        for sign in (-1,1):
            queue = [(rows[axis]*(sign*GRID),GRID)]
            while queue:
                center,radius = queue.pop()
                cap = sweep(center+radius*magnitude+NOISE,split)
                nodes += 1
                if cap<CUT:
                    worst = max(worst,cap)
                    depth = max(depth,GRID.bit_length()-radius.bit_length())
                    continue
                require(radius>1 and nodes<100000,'could not certify this panel')
                r = radius//2
                for d in (-r,r):
                    mid = center+a*d
                    queue.extend(((mid+b*r,r),(mid-b*r,r)))
    return dict(upper=worst,nodes=nodes,depth=depth,zero=split)


def main() -> None:
    f,labels,ties = courses()
    records = []
    for scope in (2,1,0):
        for axis in (1,0):
            for cue in (1,2,0):
                vectors = f[:,cue] if axis==0 else f[cue,:]
                for side in (1,-1):
                    row = certificate(vectors,side*labels[scope]>0,ties)
                    records.append(dict(scope=scope,axis=axis,explicit=cue,side=side,**row))
                    print(scope,axis,cue,side,row,flush=True)
    root = dict(unit=UNIT,grid=GRID,bins=BINS,noise=NOISE,cut=CUT,online=records,
                files={p.name:sha256(p.read_bytes()).hexdigest() for p in (PANEL,MAPS,Path(__file__))})
    if RESULT.exists():
        require(json.loads(RESULT.read_bytes())==root,'changed certificate')
    else:
        with RESULT.open('x') as out:
            json.dump(root,out,indent=1,allow_nan=False)


if __name__=='__main__':
    main()
