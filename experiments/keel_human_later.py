"""E16 follow-up with staggered unknown assessment boundaries; no user-level output."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.keel_human import (
    ROOT, OUT as MAIN, Cohort, Personalized, bootstrap, blank, build, checked, continuation,
    features, interval, observe, partitions, predict, schedule, source, warm,
)
from mqr.studies.keel_human import Selector

PLAN = ROOT/'analysis/keel_human_later_plan.md'
LOCK = '29de1d0b6924b9bdf56757d7609b4e88042ea229e43fb38e35bf1c788f4d1360'
OUT = ROOT/'analysis/results/keel_human_later.json'
ARMS = ('active','uniform','first','random','frozen','full','cube','constant')


class Extended(Selector):
    """Additional conservative acquisition rule, with the existing pair phase preserved."""
    def choose(self, gain: np.ndarray, ratio: np.ndarray, policy: str,
               override: np.ndarray | None) -> np.ndarray:
        if policy not in ('cube','constant'):
            return super().choose(gain,ratio,policy,override)
        self.cash += np.cbrt(ratio.clip(0.,1.)) if policy=='cube' else .6
        take = self.cash>=1.-1.e-12
        self.cash -= take
        self.tick += 1
        self.ring.push(gain)
        return take


def staggered(user: np.ndarray, start: int, order: list[int]) -> tuple:
    """Choose five/seven supports then four strictly later outcomes; skip timestamp ties."""
    time = user[:,3]
    last = start
    a,b = [],[]
    for width in order:
        i = int(np.searchsorted(time,last,side='right'))
        if i+width>len(user):
            break
        j = int(np.searchsorted(time,time[i+width-1],side='right'))
        if j+4>len(user):
            break
        a.append(user[i:i+width])
        b.append(user[j:j+4])
        last = time[j+3]
    return a,b


def select(users: list) -> tuple:
    rng = np.random.default_rng(16166)
    available = np.zeros(8,dtype=np.int64)
    chosen,x,q,times = [],[],[],[]
    for u in users:
        _,past = continuation(u,14)
        if len(past)!=14:
            continue
        order = sum(([5,7] if i else [7,5] for i in rng.integers(2,size=4)),[])
        rows,tests = staggered(u,past[-1][-1,3],order)
        available[:len(tests)] += 1
        if len(tests)==8:
            chosen.append(u)
            x.append(np.concatenate(rows))
            q.append(np.stack(tests))
            times.append(np.cumsum(order))
    return chosen,np.stack(x),np.stack(q),np.stack(times),available.tolist()


def simulate(arm: str, data: Cohort, x: np.ndarray, parent: Personalized,
             ends: np.ndarray, weights: np.ndarray) -> tuple:
    n = len(ends)
    s = deepcopy(parent)
    lottery = np.random.default_rng(16167).random((n,24))<.5
    matched = np.stack((lottery,~lottery),2).reshape(n,48) if arm=='random' else None
    policy = 'replay' if matched is not None else arm
    mask = schedule(s,x,data,policy,matched)
    start = predict(s,x,data.prior,data.old,True)[0]
    effects = {k:np.full_like(ends,np.nan,dtype=float) for k in
               ('brier','static','acc','lag','old_delta')}
    last = s.clock.copy()
    costs,counts = np.zeros_like(ends),np.zeros(n,int)
    calls = []
    for j,row in enumerate(data.offers.transpose(1,0,2)):
        take,stats = observe(s,x,data.prior,row,policy,None if matched is None else matched[:,j],True)
        checked(np.array_equal(take,mask[:,j]),'paid leakage')
        calls.append(stats)
        counts += take
        last[take] = row[take,3]
        i,k = np.where(ends==j+1)
        if not len(i):
            continue
        # The evaluator alone sees these strictly later questions.
        exam = data.exam[i,k]
        dt = exam[:,:,3]-s.clock[i,None]
        checked((dt>0).all(),'new targets')
        ids = exam[:,:,1]
        base = data.prior[ids]+np.einsum('nd,nkd->nk',s.live[i],x[ids])
        score = (base+s.mean[i,-1:]*np.exp(-dt/120.)).clip(0.,1.)
        target = exam[:,:,2]>=4
        effects['brier'][i,k] = ((score-target)**2).mean(1)
        effects['static'][i,k] = ((base.clip(0.,1.)-target)**2).mean(1)
        effects['acc'][i,k] = ((score>=.5)==target).mean(1)
        effects['lag'][i,k] = exam[:,0,3]-last[i]
        effects['old_delta'][i,k] = predict(s,x,data.prior,data.old,True)[0][i]-start[i]
        costs[i,k] = counts[i]
    checked(all(np.isfinite(y).all() for y in effects.values()),'incomplete panel')
    vectors = {k:y.mean(1) for k,y in effects.items()}
    vectors['paid'] = mask.sum(1)
    vectors['max_old'] = effects['old_delta'].max(1).clip(min=0.)
    for name,cols in [('even',ends%2==0),('odd',ends%2==1)]:
        if cols.sum() and np.all(cols.sum(1)>0):
            vectors[name] = (effects['brier']*cols).sum(1)/cols.sum(1)
            vectors['static_'+name] = (effects['static']*cols).sum(1)/cols.sum(1)
    agg = {k:interval(v,weights) for k,v in vectors.items()}
    return dict(scores=agg,cumulative=costs.sum(0).tolist(),brier=effects['brier'].mean(0).tolist(),
                totals={k:sum(s[k] for s in calls) for k in calls[0]}),vectors


def compare(arms: tuple,data: Cohort,x: np.ndarray,parent: Personalized,ends: np.ndarray) -> dict:
    a,v = {},{}
    w = bootstrap(len(ends))
    for name in arms:
        a[name],v[name] = simulate(name,data,x,parent,ends,w)
    comparisons = {}
    for first in arms:
        if first in arms:
            for second in arms:
                if first!=second:
                    comparisons[first+'-'+second] = {
                        k:interval(y-v[second][k],w) for k,y in v[first].items()}
    print('N',len(ends))
    for name,b in a.items():
        print(name,b['totals']['asked'],*(round(t[0],6) for k,t in b['scores'].items()
                                         if k in ('brier','static','odd','even','max_old')))
    return dict(n=len(ends),arms=a,contrasts=comparisons)


def main() -> None:
    checked(LOCK==sha256(PLAN.read_bytes()).hexdigest(),'supplementary design')
    records,g = source()
    old,_,users = partitions(records)
    prior,counts,x,_ = features(old,g)
    a,offered,exam,ends,available = select(users)
    all_data,_ = build(users,prior)
    old_root = blank(len(all_data.initial),x,counts)
    warm(old_root,all_data,x)
    regular = compare(('active','uniform','first','full'),all_data,x,old_root,
                      np.tile(np.arange(6,49,6),(len(all_data.initial),1)))
    original = json.loads(MAIN.read_bytes())
    for name,arm in regular['arms'].items():
        ref = original['arms'][name]['scores']['brier'][0]
        checked(abs(ref-arm['scores']['brier'][0])<1.e-12,'E16 replication')
    d,_ = build(a,prior)
    root = blank(len(a),x,counts)
    root.selector = Extended(len(a))
    warm(root,d,x)
    paid = np.zeros(len(a),dtype=int)
    for row in d.offers.transpose(1,0,2):
        take,_ = observe(root,x,prior,row,'active',None,True)
        paid += take
    checked((paid==24).all() and (ends[:,-1]==48).all(),'common historical payment')
    data = replace(d,offers=offered,exam=exam)
    later = compare(ARMS,data,x,root,ends)
    out = dict(plan=LOCK,base=sha256(MAIN.read_bytes()).hexdigest(),
               code=sha256(Path(__file__).read_bytes()).hexdigest(),
               regular=regular,staggered=later,available=available,
               inherited=144*len(a),shared=386655)
    OUT.write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
