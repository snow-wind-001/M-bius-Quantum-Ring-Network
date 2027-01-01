"""Exploratory feature screening on E31 development archives only."""
from __future__ import annotations

import json

import numpy as np

from experiments import arc_engine as sim
from experiments.arc_engine_score import Exam, AT, L, R, observe
from mqr.studies.arc_engine import initial


def split(n=6):
    raw = json.loads(sim.OUT.read_text())
    tests = [raw['tests'][str(i)] for i in range(sim.N)]
    ex = [Exam([row[d] for row in tests]) for d in (0,1)]
    streams = []
    for seed in sim.SEEDS[:n]:
        row = raw['streams'][str(seed)]
        ds = []
        for g in row['games']['main'][:12]:
            for t,e in zip(AT,g['events']):
                x = observe(g['history'][:t],e['choices'])[0].astype(float)
                ds.append((x,np.array(e['p'])))
        streams.append((row['source'],ds))
    return ex,streams


def cross(x, mode, strength):
    if mode == 'base':
        return x
    slim = np.r_[0:4,9:17,19:21,23:27,39:43,116:117]
    y = x[...,slim].clip(0.,1.)
    empty = x[...,16]
    recent = x[...,19]
    def product(a,b):
        return (a[..., :, None]*b[..., None, :]).reshape(*x.shape[:-1],-1)
    gates = np.stack([x[...,0]+x[...,1],x[...,10],empty,recent],axis=-1)
    if mode == 'gates':
        extra = product(gates,y)
    if mode == 'polynomial':
        extra = product(y,y)
        ix,jx = np.triu_indices(y.shape[-1],1)
        extra = extra[...,ix*y.shape[-1]+jx]
    if mode == 'indicator':
        extra = np.concatenate(((x[...,23:117] > 0).astype(float),
                                (x[...,23:117] > 1.25).astype(float)),axis=-1)
    if mode == 'boost':
        extra = product(gates-.5,x[...,np.r_[23:53,73:115]].clip(0.,1.))
    if mode == 'phase':
        phase = x[...,53:57].sum(-1)
        extra = x[...,np.r_[23:53,73:115]].clip(0.,1.)*phase[...,None]
    if mode == 'sparse':
        extra = np.concatenate(((x[...,23:117] > 0).astype(float),product(gates,y)), axis=-1)
    return np.concatenate([x,extra*strength],axis=-1)


def run(ex,streams,mode,strength):
    test = [cross(e.x,mode,strength) for e in ex]
    dim = test[0].shape[-1]
    ridge = np.r_[np.full(23,.5),np.full(30,2.),np.full(20,.5),np.full(56,2.),np.ones(dim-129)]**2
    initial_score = np.r_[initial(),np.zeros(dim-129)]
    for reg in [1.,3.]:
        results = [[] for _ in range(3)]
        for d,ds in streams:
            h = np.diag(ridge*reg)
            rhs = h@initial_score
            for j,(x,p) in enumerate(ds):
                X = cross(x,mode,strength)
                y = np.sign(p[R]-p[L])
                nz = y != 0
                f = X[R[nz]]-X[L[nz]]
                h += f.T@f/120
                rhs += y[nz]@f/120
                if j not in (15,47,95):
                    continue
                w = np.linalg.solve(h,rhs)
                domain = d if j<48 else 1-d
                field = test[domain]@w
                margins = field[:,R]-field[:,L]
                e = ex[domain]
                ok = (margins>0)==(e.y>0)
                results[(15,47,95).index(j)].append((ok[e.strict].mean(),ok[e.positive].mean()))
        print(mode,strength,reg,dim,np.round(np.array(results).mean(1).T,4).tolist(),flush=True)


if __name__ == '__main__':
    exams,cohort = split()
    for method in ('base','gates','indicator','phase','boost','sparse','polynomial'):
        for k in ((1,) if method == 'base' else (.5,1.5,3.)):
            run(exams,cohort,method,k)
