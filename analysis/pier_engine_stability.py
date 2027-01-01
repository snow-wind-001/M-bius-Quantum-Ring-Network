"""Post-hoc diagnostic. Refit two fixed objectives via line search on existing paid data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.pier_engine_check import BASE, M, digest, fit, observation, training
from experiments.arc_engine_score import interval
from experiments.pier_engine_score import draw
from experiments.reef_engine_dev import save

OUT = BASE/'pier_engine_stability.json'


def search(data: tuple, center: np.ndarray, reg: np.ndarray, fixed: np.ndarray) -> tuple:
    """Independent KKT step with Armijo backtracking. Cap at 30 iterations, record convergence."""
    x,y = data
    f = (M@x)[y!=0]*y[y!=0,None]
    def objective(v):
        return .5*((v-center)@reg@(v-center))+np.logaddexp(0.,-4.*(f@v)).sum()/1920.
    constraints = len(fixed)
    weights = center.copy()
    reductions = 0
    for i in range(30):
        p = .5*(1.-np.tanh(2.*(f@weights)))
        h = reg+(f.T*(p*(1.-p)))@f/120.
        g = reg@(weights-center)-p@f/480.
        matrix = np.block([[h,fixed.T],[fixed,np.zeros((constraints,constraints))]])
        step = np.linalg.solve(matrix,np.r_[g,np.zeros(constraints)])[:len(center)]
        norm = np.linalg.norm(step)
        if norm<1.e-6:
            break
        a = 1.
        while objective(weights-a*step)>objective(weights)-1.e-4*a*(step@g):
            a /= 2.
            reductions += 1
            if a<1.e-10:
                break
        weights -= a*step
    assert np.max(np.abs(fixed@(weights-center)))<1.e-9
    return weights,i+1,float(norm),reductions


def main() -> None:
    path = BASE/'pier_engine_games.json'
    scores = BASE/'pier_engine.json'
    raw = json.loads(path.read_text())
    data = json.loads(scores.read_text())
    panels = [z for i in range(280) for z in raw['tests'][str(i)]]
    x = np.stack([observation(z['history'],z['choices']) for z in panels])
    labels = np.sign(np.array([z['ranks'][1:] for z in panels])@M.T)
    assert np.all(labels!=0)
    users,_,boards = draw(np.array(data['orders']))
    metrics = {}
    diagnostics = {}
    for i,seed in enumerate(data['seeds']):
        s,t = [k-1 for k in data['orders'][i]]
        paths = raw['streams'][str(seed)]['paths']
        src,dst = training(paths['common'],True),training(paths['main'],False)
        w,h,_ = fit(src,np.eye(106)[0],.01*np.eye(106))
        c = src[0][:,1]-src[0][:,0]
        c = c[(c@w)*src[1][:,0]>0.]
        c = np.column_stack((c[np.argsort(abs(c@w))[:3]],np.zeros((3,14))))
        center = np.r_[w,np.zeros(14)]
        z = np.concatenate((x[:,t],2*(x[:,t,:,:14]-x[:,s,:,:14])),axis=-1)
        for mode in ('main','copy'):
            base = .01*np.eye(120)
            if mode=='main':
                base[:106,:106] = h
            trajectory = [center]
            for j in range(1,13):
                tail = tuple(a[:j] for a in dst)
                u,n,remaining,cuts = search(tail,center,base,c)
                diagnostics.setdefault(mode,[]).append([n,remaining,cuts])
                trajectory.append(u)
            weights = np.stack(trajectory)
            def rates(matrix,task,readouts):
                vals = matrix@readouts.T
                ok = np.sign(vals.transpose(2,0,1)@M.T)==labels[:,task]
                return (ok.sum(2).reshape(len(weights),280,3).sum(2)@boards.T)/(840*120)
            now = rates(z,t,weights)
            previous = rates(x[:,s],s,.5*(weights[:,:106]+w))
            item = dict(early=now[1:9].mean(0),end=now[-1],worst=previous[0]-previous.min(0))
            metrics.setdefault(mode,[]).append(item)
    result = dict(code=digest(Path(__file__)),raw=digest(path),score=digest(scores))
    values = {}
    for mode in ('main','copy'):
        diag = np.array(diagnostics[mode])
        values[mode] = {k:(np.stack([r[k] for r in metrics[mode]],1)*users).sum(1)
                        for k in ('early','end','worst')}
        result[mode] = dict(max_iterations=int(diag[:,0].max()),max_step=float(diag[:,1].max()),
                            backtracked=int((diag[:,2]>0).sum()),
                            estimates={k:interval(z) for k,z in values[mode].items()})
    result['difference'] = {k:interval(v-values['copy'][k]) for k,v in values['main'].items()}
    save(OUT,result)
    print(result)


if __name__=='__main__':
    main()
