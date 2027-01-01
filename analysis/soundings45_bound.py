"""E45. Exact three-column four-ply capacity certificates with a shared tie band."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent/'results'
MAPS = DATA/'soundings45_score.npz'
OUT = DATA/'soundings45_bound.json'
PANELS = {k: DATA/f'soundings45_{k}.json' for k in ('exam','online')}
UNIT = 1 << 36
DEN = 12*UNIT
GRID = 1 << 18
NOISE = 1 << 28
CUT = 34560
WIDTH = 40
FACTOR = 32


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def condition(delta: np.ndarray, tie: np.ndarray, side: int) -> np.ndarray:
    """Apply sign to the integer teacher gap, then break true ties by physical ID."""
    require(side in (-1,1) and delta.shape == tie.shape, 'teacher inputs')
    return np.where(delta == 0,tie,side*delta > 0)


def course(part: str, model: str) -> tuple:
    """Rebuild the exact 3 times by 3 spatial operators from the physical board."""
    rows = json.loads(PANELS[part].read_bytes())['panels']
    points = np.asarray([r['points'] for r in rows])
    target = np.asarray([r['ownership'] for r in rows],np.int64)
    first,second = np.triu_indices(16,1)
    tied = (points[:,second]<points[:,first]).ravel()
    name = f'{part}_{model}'
    with np.load(MAPS,allow_pickle=False) as saved:
        x = saved[name+'_scores']
        known = {1:saved[name+'_correct'],-1:saved[name+'_white_correct']}
    require(x.shape == target.shape == (360,3,100) and x.dtype == np.float64
            and np.isfinite(x).all() and np.max(np.abs(target))<=1000000, 'malformed fields')
    bits = max(float(v).as_integer_ratio()[1].bit_length()-1 for v in x.flat)
    require(bits<=36 and np.max(np.abs(x)) <= 2., 'grid or range changed')
    exact = (x*UNIT).astype(np.int64)
    require(np.array_equal(exact/UNIT,x), 'non-dyadic map')

    def features(maps: np.ndarray, unit: int) -> np.ndarray:
        snapshots = maps.copy()
        snapshots[:,1:] = maps[:,:1]-maps[:,1:]
        require(np.max(np.abs(snapshots))<=2*unit, 'input amplitude')
        out = np.empty((3,3,len(rows),100),np.int64)
        cells = np.arange(100)
        for pos in range(100):
            dist = (pos//10-cells//10)**2+(pos%10-cells%10)**2
            for k in range(3):
                keep = dist==k
                factor = 12//int(keep.sum())
                out[:,k,:,pos] = snapshots[:,:,keep].sum(2).T*factor
        values = out[:,:,np.arange(len(rows))[:,None],points]
        return (values[...,second]-values[...,first]).reshape(3,3,-1)

    gaps = features(exact,UNIT)
    truth = features(target,1000000)
    for side in (1,-1):
        right = np.where(truth==0,tied,side*truth>0)
        predicted = np.where(abs(gaps)<=DEN*1.e-12,tied,side*gaps>0)
        correct = (predicted==right).reshape(9,120,360).sum(-1)
        np.testing.assert_array_equal(correct,known[side])
    info = dict(bits=bits,max_frame=float(np.abs(x).max()),
                max_delta=float(np.abs(x[:,:1]-x[:,1:]).max()),
                ties=int((truth[1,0]==0).sum()),
                natural=[int(known[side][3].sum()) for side in (1,-1)])
    return gaps,truth[1,0],tied,info


def signed(x: np.ndarray, right: np.ndarray, tied: np.ndarray) -> tuple:
    """Signed columns, ordered so examples solved by a tie appear first."""
    require(x.shape==(3,len(right)) and right.shape==tied.shape and x.dtype==np.int64
            and np.max(np.abs(x))<=4*DEN, 'bad features')
    same = right==tied
    order = np.r_[np.flatnonzero(same),np.flatnonzero(~same)]
    return np.ascontiguousarray((x*np.where(right,1,-1))[:,order]),int(same.sum())


def witness(data: np.ndarray, split: int, axis: int, side: int) -> dict:
    """A local search produces a feasible score. Only the explicit proof below is needed."""
    a,b = (axis+1)%3,(axis+2)%3
    fixed = data[axis]*(GRID*side)
    step = DEN*GRID//32768
    best = -1
    point = (0,0)
    for k in range(5,18):
        delta = GRID >> k
        u,v = point
        for i in range(u-2*delta,u+2*delta+1,delta):
            mid = fixed+i*data[a]
            for j in range(v-2*delta,v+2*delta+1,delta):
                z = mid+j*data[b]
                start = np.clip((NOISE-z[:split])//step+1,0,2049)
                stop = np.clip((z[split:]-NOISE+step-1)//step,0,2049)
                values = (np.bincount(start,minlength=2050)-np.bincount(stop,minlength=2050))
                scores = values[:-1].cumsum()+len(z)-split
                t = int(scores.argmax())
                if scores[t]>best:
                    best = int(scores[t])
                    point = (i,j)
                    ticks = t
    w = [0,0,0]
    w[axis],w[a],w[b] = GRID*side,*point
    margin = np.asarray(w,np.int64)@data
    margin[:split] += ticks*step
    margin[split:] -= ticks*step
    exact = int((margin[:split]>=0).sum()+(margin[split:]>0).sum())
    require(best==int((margin>NOISE).sum()),'wrong witness')
    return dict(weight=w,ticks=ticks,robust=best,exact=exact)


def sweep(upper: np.ndarray, split: int, step: int, low: int, high: int) -> np.ndarray:
    """Upper counts for common threshold buckets [j step, (j+1) step)."""
    count = high-low+1
    start = np.clip((-upper[:split])//step-low,0,count)
    stop = np.clip(upper[split:]//step+1-low,0,count)
    events = np.bincount(start,minlength=count+1)-np.bincount(stop,minlength=count+1)
    return events[:-1].cumsum()+len(upper)-split


def certificate(data: np.ndarray, split: int, cutoff: int, budget: int = 120000) -> dict:
    """Refine cells that might reach cutoff. A returned bound is valid even if unresolved."""
    require(data.ndim==2 and data.shape[0]==3 and data.dtype==np.int64
            and np.abs(data).max()<=4*DEN and 0<=split<=data.shape[1], 'invalid columns')
    require(1<=cutoff<=data.shape[1], 'invalid cutoff')
    limit = split
    nodes,depth,floor = 0,0,0
    for axis in range(3):
        p,q = data[(axis+1)%3],data[(axis+2)%3]
        for sign in (-1,1):
            root = data[axis]*(sign*GRID)
            # Bucket width at the root is 1/FACTOR. The all-tied limit covers tau >= 13.
            stack = [(root,p,q,GRID,0,13*FACTOR-1,split,0)]
            while stack:
                c,a,b,r,lo,hi,h,base = stack.pop()
                nodes += 1
                depth = max(depth,GRID.bit_length()-r.bit_length())
                radius = (np.abs(a)+np.abs(b))*r+NOISE
                step = DEN*r//FACTOR
                possible = sweep(c+radius,h,step,lo,hi)+base
                upper = int(possible.max())
                if upper<cutoff or r==1:
                    limit = max(limit,upper)
                    floor += int(r==1 and upper>=cutoff)
                    continue
                require(nodes<budget, 'unresolved cells exceed budget')
                critical = np.flatnonzero(possible>=cutoff)
                # The exterior bins have upper at most cutoff-1.
                if len(critical)<len(possible):
                    limit = max(limit,int(possible[possible<cutoff].max()))
                left,right = lo+int(critical[0]),lo+int(critical[-1])
                # When the sign is fixed beyond the largest surviving tie band,
                # positive rows count once and negative rows can be dropped.
                bound = radius+(right+1)*step
                keep = np.abs(c)<=bound
                base += int((c>bound).sum())
                h = int(keep[:h].sum())
                c,a,b = c[keep],a[keep],b[keep]
                half = r//2
                for offset in (-half,half):
                    mid = c+offset*a
                    for shift in (-half,half):
                        stack.append((mid+shift*b,a,b,half,2*left,2*right+1,h,base))
    return dict(upper=limit,nodes=nodes,depth=depth,unresolved=floor)


def verify(part: str, model: str) -> dict:
    gaps,truth,tied,info = course(part,model)
    candidates = []
    for side in (1,-1):
        right = condition(truth,tied,side)
        for axis in (0,1):
            cue = axis
            pair = signed(gaps[:,cue] if axis==0 else gaps[cue],right,tied)
            candidates.append(dict(axis=axis,cue=cue,side=side,**witness(*pair,1-axis,side)))
    lower = max(c['exact'] for c in candidates)
    cutoff = min(CUT,lower+WIDTH)
    print(part,model,lower,'threshold',cutoff,flush=True)
    proof = []
    for axis in (0,1):
        for cue in range(3):
            x = gaps[:,cue] if axis==0 else gaps[cue]
            for side in (1,-1):
                right = condition(truth,tied,side)
                data,split = signed(x,right,tied)
                result = certificate(data,split,cutoff)
                proof.append(dict(axis=axis,cue=cue,side=side,zero=split,**result))
                print(part,model,axis,cue,side,result,flush=True)
    upper = max(v['upper'] for v in proof)
    require(upper>=lower, 'invalid interval')
    return dict(**info,lower=lower,upper=upper,cutoff=cutoff,candidates=candidates,
                status='below' if upper<CUT else 'witness' if lower>=CUT else 'open',proof=proof)


def main() -> None:
    inputs = [Path(__file__),MAPS,*PANELS.values()]
    hashes = {p.name:sha256(p.read_bytes()).hexdigest() for p in inputs}
    result = {part:{m:verify(part,m) for m in ('more','pair')} for part in PANELS}
    require(hashes=={p.name:sha256(p.read_bytes()).hexdigest() for p in inputs},'changed inputs')
    record = dict(sources=hashes,unit=UNIT,grid=GRID,noise=NOISE,cut=CUT,panels=result)
    if OUT.exists():
        require(json.loads(OUT.read_bytes())==record,'changed certificate')
    else:
        with OUT.open('x') as f:
            json.dump(record,f,indent=1,allow_nan=False)


if __name__ == '__main__':
    main()
