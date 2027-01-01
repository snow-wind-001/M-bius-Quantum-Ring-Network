"""Student-paired summaries. All paths, including failures and all label costs, are kept."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'analysis/results'


def read(name: str, plan: str) -> dict:
    data = json.loads((DATA/f'sail_{name}.json').read_text())
    if data['plan']!=sha256((ROOT/f'analysis/sail_{plan}.md').read_bytes()).hexdigest():
        raise ValueError('Plan mismatch')
    return data


def paired(x) -> list:
    a = np.asarray(x,dtype=float)
    if a.ndim!=1 or not np.isfinite(a).all():
        raise ValueError('Expected a finite vector of student differences')
    idx = np.random.default_rng(17771).integers(len(a),size=(10000,len(a)))
    return [a.mean(),*np.quantile(a[idx].mean(1),[.025,.975])]


def loop() -> dict:
    z = read('loop','plan')
    report,values = {},{}
    for name,r in z['runs'].items():
        curve = np.array(r['curve'])
        passed = curve>=.8
        first = np.where(passed.any(1),passed.argmax(1)*4,17)
        f = np.array([np.max([np.subtract(r['old'][j][j],v[j]) for v in r['old'][j:]],0)
                      for j in range(3)])
        def exam(arm,c):
            return np.array(arm[c]['hit'])
        values[name] = dict(f=f.mean(0),cost=first[1:].mean(0),
                            **{c:exam(r['exams'],c) for c in ['A','B','N','U','H','rename']})
        steps = np.asarray([v['step'] for v in r['rows']])
        effect = np.asarray(r['effects'])
        changes = np.abs(effect[:,:,0]-steps)
        report[name] = dict(n80=first.mean(1).tolist(),unmet=(first==17).sum(1).tolist(),
                            old_drop=f.mean(1).tolist(),avg={k:v.mean() for k,v in values[name].items()},
                            mean_delta=steps.mean(),moved=int((steps>0).sum()),
                            rotated=int((effect[:,:,1]>1.e-6).sum()),mean_rotation=effect[:,:,1].mean(),
                            max_norm_error=changes.max(),paid=int(steps.size),seconds=r['seconds'])
    live = z['runs']['skill']
    values['cut'] = {c:exam(live['cut'],c) for c in ['A','H','rename']}
    report['vs'] = {k:{s:paired(values['skill'][s]-v) for s,v in a.items()}
                    for k,a in values.items() if k!='skill'}
    report['cut'] = {k:v.mean() for k,v in values['cut'].items()}
    r = live['retire']
    mask = np.array(r['passed'])
    changed = {}
    for c in live['exams']:
        diff = np.array([(int(a,16)^int(b,16)).bit_count()
                         for a,b in zip(live['exams'][c]['decisions'],r['exams'][c]['decisions'])])
        changed[c] = dict(rows=int((diff[mask]>0).sum()),flips=int(diff[mask].sum()),
                          before=exam(live['exams'],c)[mask].mean(),after=exam(r['exams'],c)[mask].mean())
    report['retire'] = dict(admitted=int(mask.sum()),remaining=int((~mask).sum()),by_test=changed,
                            supported=sum(r['eligible']),cut=sum(r['cut_flips']),distill=sum(r['closed_flips']),
                            withheld=sum(r['held_flips']),bytes=r['released_bytes'])
    report['peak'] = z['peak']
    return report


def play() -> dict:
    z = read('play','plan')
    out = {}
    for domain in ['noisy','clean']:
        users = z[domain]
        a,stats = {},{}
        for name in next(iter(users.values())):
            rows = [s[name] for s in users.values()]
            def array(k):
                return np.array([s[k] for s in rows])
            assert len(rows)==32 and all(len(s['games'])==16 for s in rows)
            hit,ask = [np.array([[u[i].count('1') for u in s['log']] for s in rows]) for i in range(2)]
            assert np.array_equal(ask.sum(1),array('paid'))
            old = array('old').mean(2)
            arr = dict(acc=hit.mean(1)/64,paid=array('paid'),double=hit[:,5]/64,
                       return_old=hit[:,6]/64,drop=old[:,0]-old.min(1),final=old[:,-1])
            a[name] = arr
            n = np.array([[9 if v is None else v for r in s['checks'] for v in r['n80']] for s in rows])
            orig = [x for s in rows for x in s['original'] if x is not None]
            stats[name] = dict(avg={k:v.mean() for k,v in arr.items()},
                               steps=(hit.mean(0)/64).tolist(),cost=ask.mean(0).tolist(),
                               cold=array('cold').mean((0,2)).tolist(),old=old.mean(0).tolist(),
                               bad=array('wrong').mean(),latency=array('ms').mean()/512,
                               n80=n.mean(),unmet=int((n==9).sum()),origin_n=len(orig),
                               origin=float(np.mean(orig)) if orig else None,
                               sealed=array('sealed').mean(),stored=array('stored').mean(),
                               width=array('width').mean(),margin=array('games')[:,:,0].mean(),
                               wins=(array('games')[:,:,0]>0).mean(),
                               events={k:sum(s['events'][k] for s in rows) for k in rows[0]['events']})
        stats['vs'] = {m:{k:paired(a['soft'][k]-v) for k,v in row.items()} for m,row in a.items() if m!='soft'}
        out[domain] = stats
    return out


def calibrate(name: str) -> dict:
    z = read(name,name+'_plan')
    users = z['rows']
    out = {}
    for domain in next(iter(users.values()))['reuse']:
        results,a = {},{}
        for mode in next(iter(users.values())):
            rows = [s[mode][domain] for s in users.values()]
            d = np.array([[[item[:3] for item in block] for block in v] for v in rows])
            a[mode] = d
            results[mode] = dict(mean=d.mean((0,1,2)).tolist(),stages=d.mean((0,2)).tolist(),
                                 total=d[:,:,:,0].sum((1,2)).mean(),
                                 wake=sum(x[-1]=='wake' for v in rows for b in v for x in b))
        main = 'guard' if name=='guard' else 'reuse'
        delta = {}
        for mode,v in a.items():
            if mode!=main:
                delta[mode] = {}
                for line,key in [(slice(None),'all'),(slice(2,4),'middle'),(slice(4,None),'later')]:
                    m = (a[main]-v)[:,line]
                    delta[mode][key] = [paired(x) for x in m.mean((1,2)).T]
        results['vs'] = delta
        out[domain] = results
    return out


if __name__=='__main__':
    data = dict(loop=loop(),play=play(),calibration=calibrate('calibration'),guard=calibrate('guard'))
    (DATA/'sail_summary.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
