"""Paired per-person summaries. Decision cost and diagnostic hitting time are separate."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.loom_study import FILE, OUT, SEEDS, MODES, schedule, lock

STATS = OUT/'loom_score.json'


def interval(x: np.ndarray) -> list:
    x = np.asarray(x,dtype=float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected a finite paired vector')
    rng = np.random.default_rng(320041)
    sample = rng.integers(len(x),size=(10000,len(x)))
    return [float(x.mean()),*np.quantile(x[sample].mean(1),[.025,.975]).tolist()]


def first(a: np.ndarray, stable: bool = False) -> int:
    hit = a >= .8
    if stable:
        hit = np.minimum.accumulate(hit[::-1])[::-1]
    return int(hit.argmax()) if hit.any() else 33


def summarize(row: dict, seed: int, world: str, layout=schedule) -> tuple:
    rows = []
    seen = {}
    visits = []
    for (key,w,again,_),t in zip(layout(seed,world),row['lessons'],strict=True):
        a = np.array(t['curve'])/1024.
        actions = [p for g in t['rounds'] for p in g['steps']]
        cost = sum(event[4] for event in actions)
        moves = np.mean([event[5] for event in actions])
        assert cost == len(a)-1 and len(actions)==32
        if again:
            assert cost==0 and a[-1]==seen[key]
            visits.append(moves)
            continue
        seen[key] = a[-1]
        steps = [p[6] for p in actions if p[4]]
        missed = [p[5] for p in actions if not p[4]]
        n = first(a)
        axis = np.asarray(t['w'])
        cosine = float(w@axis)/max(1e-9,float(np.linalg.norm(axis)))
        rows.append(dict(fee=cost,n=n,stable=first(a,True),zero=float(a[0]>=.8),fail=float(n==33),
                         final=a[-1],initial=a[0],pass80=float(a[-1]>=.8),online=moves,
                         cut=t['cut']/1024.,cosine=cosine,step=np.mean(steps),unpaid=len(missed),
                         wins=sum(missed),early=np.mean([p[5] for p in actions[:8]])))
    assert len(rows)==36 and len(visits)==6
    d = {k:np.array([v[k] for v in rows]) for k in rows[0]}
    aggregates = {k:v.mean() for k,v in d.items()}
    aggregates.update(bill=d['fee'].sum(),visit=np.mean(visits),
                      infer=row['seconds'][0],update=row['seconds'][1],seconds=row['seconds'][2])
    for name in ('fee','n','stable','final','online','pass80','step','cosine'):
        for j in range(3):
            aggregates[name+str(j)] = d[name][12*j:12*j+12].mean()
        aggregates['change_'+name] = aggregates[name+'2']-aggregates[name+'0']
    return d,aggregates


def compare(path: Path, stats: Path, seeds: tuple, modes: tuple, primary: str, refs: tuple,
            layout=schedule) -> dict:
    data = json.loads(path.read_bytes())
    assert len(data['people'])==len(seeds)
    result = dict(hash=sha256(path.read_bytes()).hexdigest())
    arrays = {}
    for world in data['people'][0]:
        groups = {}
        for name in modes:
            rows = [summarize(p[world][name],s,world,layout) for p,s in zip(data['people'],seeds)]
            by = {k:np.array([r[0][k] for r in rows]) for k in rows[0][0]}
            avg = {k:np.array([r[1][k] for r in rows]) for k in rows[0][1]}
            arrays.update({f'{world}_{name}_{k}':v for k,v in by.items()})
            groups[name] = by,avg
        res = {}
        for name,(d,v) in groups.items():
            res[name] = dict(means={k:interval(x) for k,x in v.items()},totals={
                k:int(d[k].sum()) for k in ('zero','fail','pass80','unpaid','wins')})
            values = res[name]['means']
            print(world,name,*[round(values[k][0],4) for k in
                  ('bill','fee0','fee2','n','stable','final','pass80','online','cut','visit')])
        a,b = groups[primary]
        diffs = {}
        for name in refs:
            c,d = groups[name]
            both = a['zero']+c['zero']==0
            assert both.any(1).all()
            valid = both & ((a['fail']+c['fail'])==0)
            def restricted(z):
                return (both*z).sum(1)/both.sum(1)
            block = dict(matched=int(both.sum()),reached=int(valid.sum()),gain=None,
                         delta={k:interval(b[k]-d[k]) for k in b})
            if valid.any():
                block['gain'] = float(np.mean(1-a['n'][valid]/c['n'][valid]))
            block['common'] = {k:interval(restricted(a[k]-c[k])) for k in
                                ('n','stable','fee','fail','final','pass80','online')}
            block['curve'] = {k:[int((w['n'][both]<=i).sum()) for i in range(33)]
                              for k,w in ((primary,a),(name,c))}
            diffs[name] = block
        res['compare'] = diffs
        result[world] = res
    metrics = stats.with_suffix('.npz')
    if stats.exists():
        assert result==json.loads(stats.read_bytes())
        with np.load(metrics,allow_pickle=False) as old:
            assert set(arrays)==set(old) and all(np.array_equal(old[k],v) for k,v in arrays.items())
    else:
        np.savez_compressed(metrics,**arrays)
        stats.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    return result


if __name__=='__main__':
    assert json.loads(FILE.read_bytes())['inputs']==lock()
    compare(FILE,STATS,SEEDS,MODES,'transfer',MODES[1:])
