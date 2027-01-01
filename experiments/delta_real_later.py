"""E20 temporal replay, intervention and user-overlap audits. No individual rows persisted."""
from __future__ import annotations

from hashlib import sha256
import json
import zipfile

import numpy as np

from experiments.delta_real import (
    Cohort, DATA, FULL, OUT as MAIN, ROOT, checked, course, era4, era5, evaluate,
    genre_mask, interval, partition_data, partitions, readout, slots, source,
)

PLAN = ROOT/'analysis/delta_real_later_plan.md'
LOCK = '6e89f5cfc8e7b08c554bea871ba0e4f86ad9d88b84e3c21060831b5224ac2c4b'
OUT = ROOT/'analysis/results/delta_real_later.json'


def check_fences(groups: list) -> tuple:
    r,g = source()
    seq = r[np.lexsort((r[:,1],r[:,3],r[:,0]))]
    users = np.split(seq,np.flatnonzero(np.diff(seq[:,0]))+1)
    starts = {u[0,0]:u[0,3] for u in users}
    edges = np.sort(list(starts.values()))[[1000,1700,2400,4200]].tolist()+[int(seq[:,3].max())+1]
    ownership = set()
    for j,c in enumerate(groups):
        ids = c.blocks[0][:,0,0]
        checked(all(edges[j]<=starts[k]<edges[j+1] and k not in ownership for k in ids),'user')
        ownership.update(ids)
        for z in c.blocks:
            checked(z[:,:,3].min()>=edges[j] and z[:,:,3].max()<edges[j+1],'calendar')
            checked((z[:,:,0]==ids[:len(z),None]).all(),'user alignment')
        for f in (c.task,c.recall):
            checked((np.sort(f,axis=1)==np.arange(3)).all(),'task permutation')
    with zipfile.ZipFile(DATA) as z:
        lines = z.read('ml-1m/movies.dat').decode('latin1').splitlines()
    domains = genre_mask(g,sorted(set(t for row in lines for t in row.split('::')[-1].split('|'))))
    _,a,b = partitions(r)
    data = [[era4(u) for u in a],[era5(u,domains) for u in b]]
    result = []
    for j,(cohort,indices) in enumerate(zip(groups[2:],data)):
        remainder = []
        seen = {}
        for u in indices:
            blocks = course(u)
            if len(blocks)==9:
                remainder.append(u[u[:,3]>blocks[-1][-1,3]])
                seen[u[0,0]] = blocks[-1][-1,3]
        new = Cohort.make(remainder,20301+j)
        checked(len(seen)==len(cohort.recall),'wrong number recalled')
        dates = [seen[v] for v in new.blocks[0][:,0,0]]
        checked((new.blocks[0][:,0,3]>dates).all(),'reused assessment timestamps')
        result.append(new)
    return result,edges


def predictions(c: Cohort, x: np.ndarray, rates: np.ndarray, config: dict, timing: dict | None = None) -> dict:
    params = config['local']['development']
    carry,reset = tuple(params['carry']),tuple(params['reset'])
    fee = tuple(config['joint']['development']['fixed'])
    late = (6,5,5)
    coef,limited = [np.array(a) for a in config['joint']['development']['coefficients']]
    def key(param,bill=fee,mode='carry'):
        model = evaluate(c,x,rates,param,bill,mode,True)
        if timing is not None and bill==fee and mode=='carry' and param in (carry,reset):
            timing['carry' if param==carry else 'reset'] = model['stats']
            baseline = evaluate(c,x,rates,param,bill,'array',True)
            checked(np.allclose(model['keys'],baseline['keys'],atol=1.e-12,rtol=0.),'coordinate test')
        return model['keys']
    local = key(reset)
    base = key(reset,FULL)
    def err(own,shared=None):
        return readout(c,x,rates,own,shared,limited if shared is None else coef)['error']
    return dict(student=err(local,key(carry)),all=err(base),reset=err(local),
                recent=err(local,key(carry,fee,'recent')),
                cut=err(local,key((*carry[:2],0.))),extra=err(key(reset,late),key(carry,late)),
                unlimited=err(base,key(carry,FULL)),
                static=evaluate(c,x,rates,reset,FULL,'carry',True)['error'])


def summarize(data: dict, use: np.ndarray, seed: int) -> dict:
    n = int(use.sum())
    checked(n>0 and use.dtype.kind=='b','no eligible rows')
    w = np.random.default_rng(seed).multinomial(n,np.ones(n)/n,5000)/n
    details = {}
    for name,rows in data.items():
        if name=='student':
            continue
        gap = (data['student']-rows)[use,1:]
        details[name] = dict(overall=interval(gap.mean(1),w),each=[interval(gap[:,j],w) for j in range(2)])
    return dict(n=n,delta=details,loss={k:z[use].mean(0).tolist() for k,z in data.items()})


def pool(data: list) -> dict:
    return {k:np.concatenate([d[k] for d in data]) for k in data[0]}


def gaps(c: Cohort) -> np.ndarray:
    return c.blocks[5][:,-1,3]-c.blocks[0][:,0,3]


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest()==LOCK,'protocol')
    core = json.loads(MAIN.read_text())
    cohorts,x,rates,_ = partition_data()
    later,cuts = check_fences(cohorts)
    checked([z.n for z in later]==[270,13],'later cohorts')
    tests = cohorts[2:]
    first = []
    report = dict(plan=LOCK,source=sha256(MAIN.read_bytes()).hexdigest(),calendar=cuts,
                  later_availability=[c.coverage for c in later])
    for j,(c,label) in enumerate(zip(tests,['earlier','later'])):
        timing = {}
        row = predictions(c,x,rates,core,timing)
        first.append(row)
        expected = core['joint'][label]['averages']
        for k in ('student','reset','all','cut','unlimited'):
            checked(np.allclose(row[k].mean(0),expected[k]['error'],rtol=0,atol=1.e-13),'main replay')
        dt = gaps(c)
        report[label] = dict(timing=timing,median_seconds=float(np.median(dt)),
                             shorter=summarize(row,dt<86400,20400+j),
                             longer=summarize(row,dt>=86400,20410+j))
    both = pool(first)
    duration = np.concatenate([gaps(c) for c in tests])
    report['shorter'] = summarize(both,duration<86400,20430)
    report['longer'] = summarize(both,duration>=86400,20431)
    report['main'] = summarize(both,np.ones(len(duration),bool),20292)
    checks = []
    # Record the order distribution only in aggregate, with independent chronology.
    for c in tests:
        studies = []
        for p in np.unique(c.task,axis=0):
            use = (c.task==p).all(1)
            delta = first[len(checks)]['student']-first[len(checks)]['all']
            studies.append(dict(order=(p+3).tolist(),n=int(use.sum()),means=delta[use,1:].mean(0).tolist()))
        checks.append(studies)
    report['orders'] = checks
    after = pool([predictions(c,x,rates,core) for c in later])
    names = np.concatenate([c.blocks[0][:,0,0] for c in tests])
    query = np.concatenate([c.blocks[0][:,0,0] for c in later])
    order = np.array([np.flatnonzero(names==k)[0] for k in query])
    same = {k:z[order] for k,z in both.items()}
    all_used = np.ones(len(query),bool)
    for label,row in [('new',after),('previous',same)]:
        report[label] = summarize(row,all_used,20440)
    report['increase'] = summarize({k:after[k]-same[k] for k in after},all_used,20440)
    report['extra_bills'] = {str(n):n*len(query) for n in (14,18)}
    OUT.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    for k in ('shorter','longer','main','new','previous','increase'):
        r = report[k]
        print(k,r['n'],r['delta']['all']['overall'],r['delta']['reset']['overall'])


if __name__=='__main__':
    main()
