"""E20. Time-fenced MovieLens 1M replay with prices frozen before the evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from time import perf_counter
import zipfile

import numpy as np

from experiments.jetty_life import continuation
from experiments.sail_human import trajectory
from experiments.shore_human import (ARCHIVE, CACHE, DATA, ROOT, SOURCE, after_first, blocks,
                                     features, genre_mask, partitions, source, star_distribution)
from mqr.studies.delta_real import Learner, checked, predict, slots

PLAN = ROOT/'analysis/delta_real_plan.md'
LOCK = 'f7a9270c732b061be683f5d9884adc2e4a6cecc79b992a865edd2c371113fcab'
OUT = ROOT/'analysis/results/delta_real.json'
FULL = (6,6,6)
BUDGETS = sorted(((6,b,c) for b in range(1,6) for c in range(b)), key=lambda a:(sum(a),a[1]))


def era4(u: np.ndarray) -> np.ndarray:
    """After all complete E13, E19 windows inside the fourth global time span."""
    u = after_first(u)
    for _ in range(2):
        past = blocks(u)
        if len(past)<4:
            break
        u = u[u[:,3]>past[-1][-1,3]]
    return u


def era5(u: np.ndarray, genre: np.ndarray) -> np.ndarray:
    """Exclude E16 completers entirely, then pass E13–15 and E17 exposures."""
    p,q = continuation(u,14)
    if len(q)==14 or len(p)<6:
        return u[:0]
    last = p[11 if len(p)==12 else 5][-1,3]
    if len(q)>=6:
        last = max(last,q[5][-1,3])
    for start in (0,1):
        used = trajectory(u,genre,start)
        if len(used)==4:
            last = max(last,used[-1][-1,3])
    return u[u[:,3]>last]


def course(u: np.ndarray) -> list[np.ndarray]:
    """Return separated support/exam/recall blocks, skipping all timestamp ties."""
    checked(np.all(np.diff(u[:,3])>=0),'unsorted')
    result = []
    for count in (6,4)*3+(4,)*3:
        if len(u)<count:
            break
        result.append(u[:count])
        u = u[u[:,3]>u[count-1,3]]
    return result


@dataclass
class Cohort:
    blocks: list
    task: np.ndarray
    recall: np.ndarray
    coverage: list

    @property
    def n(self):
        return len(self.task)

    @property
    def dates(self) -> tuple:
        return int(self.blocks[0][:,0,3].min()),max(int(x[:,-1,3].max()) for x in self.blocks)

    @classmethod
    def make(cls, users: list, seed: int) -> Cohort:
        groups = [course(u) for u in users]
        coverage = [len(users)]+[sum(len(c)>=j for c in groups) for j in range(1,10)]
        selected = sorted([c for c in groups if len(c)>=6],key=len,reverse=True)
        checked(len(selected)>0,'no test users')
        # Complete recall is a separate subcohort, never an input to a student.
        rows = [np.stack([c[j] for c in selected if j<6 or len(c)==9]) for j in range(9)]
        full = np.concatenate(rows[:6],1)
        checked(np.all(np.diff(np.sort(full[:,:,1],axis=1),axis=1)>0),'duplicate film')
        m = len(rows[-1])
        revisit = np.concatenate([full[:m]]+rows[6:],1)
        checked(np.all(np.diff(np.sort(revisit[:,:,1],axis=1),axis=1)>0),'duplicate recall film')
        for a,b in zip(rows,rows[1:]):
            checked((a[:len(b),-1,3]<b[:,0,3]).all() and
                    np.array_equal(a[:len(b),0,0],b[:,0,0]),'mixed students or simultaneous data')
        checked(np.unique(full[:,0,0]).size==len(full),'repeated person')
        rng = np.random.default_rng(seed)
        return cls(rows,rng.random((len(selected),3)).argsort(1),
                   rng.random((m,3)).argsort(1),coverage)


def partition_data() -> tuple:
    records,genres = source()
    prior,fit,_ = partitions(records,1000,1700)
    _,fees,_ = partitions(records,1700,2400)
    _,middle,late = partitions(records)
    with zipfile.ZipFile(DATA) as z:
        titles = z.read('ml-1m/movies.dat').decode('latin1').splitlines()
    names = sorted(set(tag for r in titles for tag in r.split('::')[-1].split('|')))
    domains = genre_mask(genres,names)
    groups = [fit,fees,[era4(u) for u in middle],[era5(u,domains) for u in late]]
    rows = [Cohort.make(g,20201+i) for i,g in enumerate(groups)]
    ids = np.concatenate([np.unique(prior[:,0])]+[c.blocks[0][:,0,0] for c in rows])
    checked(np.unique(ids).size==len(ids),'overlapping participants')
    prior_end = int(prior[:,3].max())
    for c in rows:
        checked(prior_end<c.dates[0],'crossed time boundary')
        prior_end = c.dates[1]
    # Title PCA uses previously cached pre-evaluation exposures, not test ratings.
    _,counts,x,_ = features(prior,genres)
    pmf,n = star_distribution(prior,len(genres))
    checked(np.array_equal(n,counts),'inconsistent counts')
    rates = np.stack([pmf[:,i:].sum(1) for i in (2,3,4)],1)
    return rows,x,rates,len(prior)


def material(rows: np.ndarray, tasks: np.ndarray, x: np.ndarray, rates: np.ndarray) -> tuple:
    """Get only the requested binary comparisons, no individual ratings in learner state."""
    movies = rows[:,:,1]
    return x[movies],rates[movies,tasks[:,None]],rows[:,:,2]>=tasks[:,None]+3


def loss(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    return ((q-y)**2).mean(1)


def evaluate(c: Cohort, x: np.ndarray, rates: np.ndarray, param: tuple, bills: tuple,
             variant: str = 'carry', measure: bool = False) -> dict:
    a,b,rho = param
    if variant=='bias':
        b = 0.
    if variant=='no_title':
        x = x.copy()
        x[:,-16:-8] = 0.
    p = Learner(c.n,x.shape[1],a,b,rotate_state=variant!='array',project=measure)
    scores,acc,entry,raw,hold,latency = [],[],[],[],[],0.
    keys = []
    max_shift = 0.
    recall = []
    for j,k in enumerate(bills):
        task = c.task[:,j]
        retention = 0. if j==0 or (variant=='recent' and j==1) else rho
        start = perf_counter()
        p.begin(task,retention,mean_only=variant=='mean')
        latency += perf_counter()-start
        rows = c.blocks[2*j]
        exam = material(c.blocks[2*j+1],task,x,rates)
        initial = predict(p.export(),*exam[:2])
        entry.append(loss(initial,exam[2]))
        raw.append(loss(*exam[1:]))
        for i in slots(k):
            selected = material(rows[:,i:i+1],task,x,rates)
            start = perf_counter()
            p.pay(*(q[:,0] for q in selected))
            latency += perf_counter()-start
            if measure:
                for old,items,reference in hold:
                    past = predict(p.read(old),*items[:2])
                    max_shift = max(max_shift,float(abs(past-reference).max()))
        key = p.read(task) if measure else p.export()
        keys.append(key)
        q = predict(key,*exam[:2])
        acc.append(((q>=.5)==exam[2]).mean(1))
        scores.append(loss(q,exam[2]))
        hold.append((task,exam,q))
    if measure:
        for j,rows in enumerate(c.blocks[6:]):
            # Other students' requested routes do not affect this subcohort.
            full = c.task[:,0].copy()
            task = c.recall[:,j]
            full[:len(task)] = task
            exam = material(rows,task,x,rates)
            recall.append(loss(predict(p.read(full)[:len(task)],*exam[:2]),exam[2]))
    checked(p.paid==sum(bills)*c.n and max_shift<1.e-11,'incorrect bill or altered skill')
    return dict(keys=np.stack(keys,1),error=np.stack(scores,1),accuracy=np.stack(acc,1),entry=np.stack(entry,1),
                recall=np.stack(recall,1) if measure else None,raw=np.stack(raw,1),
                stats=dict(n=c.n,paid=p.paid,steps=p.active,distance=p.distance,bytes=p.payload(),
                           read_error=p.drift,held_shift=max_shift,ms_per_person=latency*1000/c.n))


def calibrate(fit: Cohort, price: Cohort, x: np.ndarray, rates: np.ndarray) -> tuple:
    metric = {}
    for a,b,rho in product((.04,.12,.30),(0.,.04,.12),(0.,.5,.8,1.)):
        metric[(a,b,rho)] = evaluate(fit,x,rates,(a,b,rho),FULL)['error'].mean()
    current,reset = [min((key for key in metric if bool(key[2])==shared),key=metric.get)
                     for shared in (True,False)]
    ref = evaluate(price,x,rates,reset,FULL)['error'].mean(0)
    delta = {}
    for cost in BUDGETS:
        val = evaluate(price,x,rates,current,cost)['error'].mean(0)
        delta[cost] = val-ref
    fixed = next((cost for cost,v in delta.items() if v[1:].max()<=.0005),None)
    report = dict(carry=current,reset=reset,fixed=fixed,
                  settings=[list(k)+[v] for k,v in metric.items()],
                  gaps=[list(k)+v[1:].tolist() for k,v in delta.items()])
    return current,reset,fixed or (6,5,4),report

SECOND = ROOT/'analysis/delta_real_readout_plan.md'
LOCK2 = '6e969f65d7d53d5fb725a47e5bfac6eb6ebe74e15a32a60a1e2f0faf0e480af0'


def design(c: Cohort, x: np.ndarray, rates: np.ndarray, local: np.ndarray,
           shared: np.ndarray | None, recall: bool = False) -> tuple:
    """Build a causal output for each previously fitted task without using exam labels in features."""
    rows,anchor,truth = [],[],[]
    for j in range(3):
        task = c.recall[:,j] if recall else c.task[:,j]
        subset = c.blocks[6+j if recall else 2*j+1]
        z,p,y = material(subset,task,x,rates)
        root = np.eye(3)[task,None,:]+np.zeros_like(p[:,:,None])
        h = [root,root*p[:,:,None]]
        idx = np.arange(len(task))
        route = np.argmax(c.task[idx]==task[:,None],1)
        sigma = np.sqrt(p*(1.-p))
        for keys in (local,shared):
            if keys is None:
                continue
            val = z*keys[idx,route,None,:]
            h.append(sigma[:,:,None]*np.stack([part.sum(2) for part in np.split(val,[1,19,27],axis=2)],axis=2))
        rows.append(np.concatenate(h,2))
        anchor.append(p)
        truth.append(y)
    return np.stack(rows,1),np.stack(anchor,1),np.stack(truth,1)


def readout(c: Cohort, x: np.ndarray, rates: np.ndarray, local: np.ndarray, shared: np.ndarray | None,
            coef: np.ndarray, recall: bool = False) -> dict:
    d,p,y = design(c,x,rates,local,shared,recall)
    q = (p+np.einsum('ijkl,l->ijk',d,coef)).clip(0.,1.)
    return dict(error=((q-y)**2).mean(2),accuracy=((q>=.5)==y).mean(2))


def learn(c: Cohort, x: np.ndarray, rates: np.ndarray, carry: tuple, reset: tuple) -> tuple:
    """One fit on the earlier group, including the independent reset baseline."""
    gram = np.eye(14)
    rhs = np.zeros(14)
    for bill in [FULL]+BUDGETS:
        local = evaluate(c,x,rates,reset,bill,'array')['keys']
        shared = evaluate(c,x,rates,carry,bill,'array')['keys']
        d,p,y = design(c,x,rates,local,shared)
        f = d.reshape(-1,14)
        gram += f.T@f/(len(BUDGETS)+1)
        rhs += f.T@(y-p).ravel()/(len(BUDGETS)+1)
    return np.linalg.solve(gram,rhs),np.linalg.solve(gram[:10,:10],rhs[:10])


def price_readout(c: Cohort, x: np.ndarray, rates: np.ndarray,
                  carry: tuple, reset: tuple, coef: tuple) -> tuple:
    full = evaluate(c,x,rates,reset,FULL,'array')['keys']
    ref = readout(c,x,rates,full,None,coef[1])['error'].mean(0)
    gaps = {}
    for bill in BUDGETS:
        local = evaluate(c,x,rates,reset,bill,'array')['keys']
        shared = evaluate(c,x,rates,carry,bill,'array')['keys']
        error = readout(c,x,rates,local,shared,coef[0])['error'].mean(0)
        gaps[bill] = error-ref
    fixed = next((k for k,v in gaps.items() if v[1:].max()<=.0005),None)
    return fixed or (6,5,4),dict(fixed=fixed,coefficients=[v.tolist() for v in coef],
                                  gaps=[list(k)+v[1:].tolist() for k,v in gaps.items()])


def before() -> tuple:
    checked(sha256(PLAN.read_bytes()).hexdigest()==LOCK,'protocol')
    checked(sha256(SECOND.read_bytes()).hexdigest()==LOCK2,'supplement')
    groups,x,rates,pre = partition_data()
    carry,reset,base,first = calibrate(*groups[:2],x,rates)
    print('primary',carry,reset,first['fixed'],flush=True)
    coef = learn(groups[0],x,rates,carry,reset)
    added,second = price_readout(groups[1],x,rates,carry,reset,coef)
    print('secondary',added,second,flush=True)
    return groups,x,rates,pre,carry,reset,base,first,added,second,coef


def run(c: Cohort, x: np.ndarray, rates: np.ndarray, carry: tuple, reset: tuple,
        base: tuple, added: tuple, coef: tuple) -> tuple:
    cache = {}
    def get(param, bill, mode='carry'):
        key = (param,bill,mode)
        if key not in cache:
            cache[key] = evaluate(c,x,rates,param,bill,mode,True)
        return cache[key]

    frozen = (*carry[:2],0.)
    methods = dict(student=get(carry,base),reset=get(reset,base),all=get(reset,FULL),
                   unlimited=get(carry,FULL),cut=get(frozen,base),bias=get(carry,base,'bias'),
                   recent=get(carry,base,'recent'),mean=get(carry,base,'mean'),
                   no_title=get(carry,base,'no_title'),array=get(carry,base,'array'))
    for k in ('error','entry','keys','recall'):
        checked(np.allclose(methods['student'][k],methods['array'][k],atol=1.e-12,rtol=0.),
                'orthogonal control diverged')
    first = {k:{f:v[f] for f in ('error','accuracy','recall')} for k,v in methods.items()}
    first['population'] = dict(error=methods['student']['raw'])
    second = {}
    for name,bill,mode in [('student',added,'carry'),('reset',added,None),('all',FULL,None),
                           ('unlimited',FULL,'carry'),('cut',added,'cut'),('no_title',added,'no_title')]:
        local = get(reset,bill,'no_title' if mode=='no_title' else 'carry')['keys']
        if mode is None:
            shared = None
        elif mode=='cut':
            shared = get(frozen,bill)['keys']
        else:
            shared = get(carry,bill,mode)['keys']
        inputs = x.copy()
        if mode=='no_title':
            inputs[:,-16:-8] = 0.
        fit = coef[int(mode is None)]
        second[name] = readout(c,inputs,rates,local,shared,fit)
        second[name]['recall'] = readout(c,inputs,rates,local,shared,fit,True)['error']
    timing = {k:v['stats'] for k,v in methods.items()}
    return first,second,timing


def interval(z: np.ndarray, weights: np.ndarray) -> list:
    return [z.mean(),*np.quantile(weights@z,[.025,.975])]


def report(groups: list, seed: int) -> dict:
    values = {arm:{k:np.concatenate([g[arm][k] for g in groups],axis=0) for k in v}
              for arm,v in groups[0].items()}
    n = len(values['student']['error'])
    m = len(values['student']['recall'])
    draws = np.random.default_rng(seed)
    weights = draws.multinomial(n,np.ones(n)/n,5000)/n
    other = draws.multinomial(m,np.ones(m)/m,5000)/m
    diffs = {}
    for name,data in values.items():
        if name=='student':
            continue
        delta = values['student']['error']-data['error']
        row = dict(paired=interval(delta[:,1:].mean(1),weights),
                   by_task=[interval(delta[:,j],weights) for j in range(3)])
        if 'recall' in data:
            row.update(recall=interval((values['student']['recall']-data['recall']).mean(1),other))
        diffs[name] = row
    gate = bool(diffs['all']['paired'][2]<.002 and diffs['reset']['paired'][2]<0.)
    return dict(n=n,recalled=m,deltas=diffs,quality_gate=gate,
                averages={a:{k:v.mean(0).tolist() for k,v in d.items()} for a,d in values.items()})


FROZEN = ROOT/'analysis/delta_real_frozen.md'
LOCK3 = '0da26426963b9c938242549bb9d95af5e4d64d363a80b4fa647804611407a6f0'


def main() -> None:
    groups,x,rates,pre,carry,reset,base,first,added,second,coef = before()
    checked(sha256(FROZEN.read_bytes()).hexdigest()==LOCK3 and
            (carry,reset,first['fixed'],base,second['fixed'],added)==(
                (.12,.12,.8),(.04,.12,0.),None,(6,5,4),(6,5,3),(6,5,3)), 'frozen prices')
    checked([g.n for g in groups]==[541,579,788,316],'frozen users')
    shared = pre+30*(groups[0].n+groups[1].n)
    people = sum(g.n for g in groups[2:])
    data = dict(plan=LOCK,secondary=LOCK2,frozen=LOCK3,source=SOURCE,input_sha256=ARCHIVE,
                title=sha256(CACHE.read_bytes()).hexdigest(),prior=pre,shared=shared,
                dates=[g.dates for g in groups],availability=[g.coverage for g in groups],
                costs={k:dict(personal=people*sum(b),total=shared+people*sum(b))
                       for k,b in [('base',base),('added',added),('full',FULL)]},
                local=dict(development=first),joint=dict(development=second))
    results = [run(group,x,rates,carry,reset,base,added,coef) for group in groups[2:]]
    for j,name in enumerate(['local','joint']):
        for label,source_groups in [('all',results),('earlier',results[:1]),('later',results[1:])]:
            row = report([r[j] for r in source_groups],20290+len(source_groups))
            data[name][label] = row
            print(name,label,row['deltas']['all']['paired'],row['deltas']['reset']['paired'],flush=True)
    data['cost_profile'] = [r[2] for r in results]
    OUT.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
