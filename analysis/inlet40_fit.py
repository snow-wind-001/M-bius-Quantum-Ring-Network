"""Train an abstention rule on completed E39 purchase records only."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from experiments import sound39_run as base
from mqr.studies.inlet40_features import CAP, COLUMNS, MIN_PAID, describe, require
from mqr.studies.sound39_student import Pupil

OUT = base.env.DATA/'inlet40_fit.json'


class Recorder(Pupil):
    """Keep observations pending until the course suffix is available for supervision."""

    def begin(self, key: tuple) -> None:
        super().begin(key)
        self.prefixes = []

    def choose(self, x: np.ndarray, pts: list, review: tuple | None=None) -> tuple:
        ij, act, buy, gain = super().choose(x,pts,review)
        if buy and len(self.cards)>=MIN_PAID:
            self.prefixes.append(describe(self,x,ij,gain))
        return ij,act,buy,gain

    def finish(self) -> tuple:
        w = self.mean()
        pairs = [(v,float(((delta@w > 1.e-12)!=act).mean())) for v,delta,act in self.prefixes]
        paid = len(self.cards)
        require(len(pairs)==max(paid-MIN_PAID,0), 'wrong prefix count')
        self.seal()
        return paid, pairs


def histories() -> tuple:
    records, sources = [], {}
    keys = base.inputs()
    for seed in base.SEEDS:
        source = base.DIR/f'{seed}.json'
        sources[str(seed)] = sha256(source.read_bytes()).hexdigest()
        logs = base.run.load(seed,keys,base.DIR)
        for arm in ('bank','solo'):
            student = Recorder(arm)
            rng = random.Random(f'court38/{seed}')
            for i,(_,words,_) in enumerate(base.env.curriculum(seed)):
                student.begin(words)
                for j,style in enumerate(rng.sample(range(3),2)):
                    k = 2*i+i//3+j
                    prev = logs[arm]['games'][k]
                    require(not prev['review'],'unexpected review')
                    base.game(seed,k,(None,words,None,None),style,False,student,base.env.lang.load(),
                              None,prev)
                paid,rows = student.finish()
                records.append((seed,arm,paid,rows))
                if i%3==2:
                    rng.randrange(3)
    return records,sources


def fit(x: np.ndarray,y: np.ndarray) -> tuple:
    scale = np.maximum(x.std(0),1.e-10)
    z = (x-x.mean(0))/scale
    w = np.linalg.solve(z.T@z + len(x)*.03*np.eye(z.shape[1]),z.T@(y-y.mean()))/scale
    return w.round(12),round(float(y.mean()-x.mean(0)@w),12)


def calibration(records: list) -> dict:
    rows = [(seed,v,y) for seed,arm,paid,course in records for v,y in course]
    seed,x,y = [np.array(col) for col in zip(*rows)]
    errors = {}
    for method,values in [('full',x),('count',x[:,:2])]:
        predictions = np.zeros_like(y)
        for test in np.array_split(np.unique(seed),6):
            mask = np.isin(seed,test)
            coef,bias = fit(values[~mask],y[~mask])
            predictions[mask] = values[mask]@coef+bias
        errors[method] = float(np.mean((predictions-y)**2))
    coef,bias = fit(x,y)
    target = sum(min(CAP,paid) for _,_,paid,_ in records)
    by_course = np.full((len(records),17), np.inf)
    for i,(_,_,paid,course) in enumerate(records):
        for j,(v,_) in enumerate(course,MIN_PAID):
            by_course[i,j] = round(float(v@coef+bias),12)
        by_course[i,paid] = -np.inf
    cuts = np.unique(by_course[np.isfinite(by_course)])
    cuts = np.r_[cuts[0]-1.,(cuts[1:]+cuts[:-1])/2.,cuts[-1]+1.].round(12)
    def counts(c):
        return np.argmax(by_course<=c,axis=1)
    price = min(cuts,key=lambda c:(abs(int(counts(c).sum())-target),-counts(c).sum(),c))
    stopped = counts(price)
    fees = {}
    for arm in ('bank','solo'):
        ix = [i for i,row in enumerate(records) if row[1]==arm]
        total = np.array([records[i][2] for i in ix])
        fees[arm] = dict(original=int(total.sum()),cap=int(np.minimum(total,CAP).sum()),
                         gate=int(stopped[ix].sum()),shortened=int((stopped[ix]<total).sum()))
    return dict(columns=list(COLUMNS),weights=coef.tolist(),intercept=bias,threshold=float(price),
                observations=len(rows),mse=errors,cost=fees,target=target)


if __name__=='__main__':
    records,sources = histories()
    report = calibration(records)
    print(report)
    report['records'] = sources
    report['inputs'] = base.env.lock(('analysis/inlet40_fit.py','analysis/inlet40_fit_plan.md',
                                      'mqr/studies/inlet40_features.py'))
    if OUT.exists():
        require(report==json.loads(OUT.read_bytes()),'refit differs')
    else:
        with OUT.open('x') as f:
            json.dump(report,f,indent=1,allow_nan=False)
