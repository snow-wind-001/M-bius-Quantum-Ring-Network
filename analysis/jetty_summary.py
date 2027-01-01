"""Paired summaries. Equal weight per archived student, unobserved crossings cost 17."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'analysis/results'
BOOT = np.random.default_rng(151623).integers(32, size=(10000,32))


def paired(values: np.ndarray) -> list:
    if values.shape != (32,):
        raise ValueError('One estimate per student')
    return [float(values.mean()), *np.percentile(values[BOOT].mean(1),[2.5,97.5]).tolist()]


def times(curve: np.ndarray) -> np.ndarray:
    """[stage,check,student] -> [stage,student]. Count all students."""
    ok = curve >= .8
    return np.where(ok.any(1),4*ok.argmax(1),17)


def main() -> None:
    source = (RESULTS/'jetty_online.json').read_bytes()
    obj = json.loads(source)
    assert obj['plan']==sha256((ROOT/'analysis/jetty_plan.md').read_bytes()).hexdigest()
    runs = obj['runs']
    panels = {k:v for r in runs.values() for k,v in r['exams'].items()}
    online, speed, bench = {}, {}, {}
    for mode, r in runs.items():
        rows = r['rows']
        assert len(rows)==64
        def stack(name):
            return np.array([item[name] for item in rows])
        steps, grad = stack('step'), stack('grad')
        assert np.isfinite(steps).all() and (steps[stack('evidence')==0]==0).all()
        assert np.array_equal(stack('evidence'),np.array([t['evidence'] for t in runs['live']['rows']]))
        a = np.array(r['mass'])
        online[mode] = dict(paid=64*32, informative=int(np.count_nonzero(stack('evidence'))),
            nonzero=int(np.count_nonzero(steps)),step=float(steps.mean()),
            settled=float(stack('bit').mean()),accuracy=float(stack('hits').mean()/32),
            route=float((stack('pick')==stack('target')).mean()),
            inference_ms=float(stack('infer_s').mean()*1000),learning_ms=float(stack('learn_s').mean()*1000),
            grad=(grad>0).sum(axis=(0,1)).tolist(),gain_grad=int(np.count_nonzero(stack('gain_grad'))),
            gamma=float(np.mean(r['gamma'])),raw_ratio=float(np.median(a[:,0]/a[:,1])),
            changed_ratio=float(np.median(a[:,2]/a[:,3])))
        if r['curve']:
            h = times(np.array(r['curve']))
            speed[mode] = dict(capped=h.mean(1).tolist(),fail=(h>16).sum(1).tolist(),
                               end=np.mean(np.array(r['curve'])[:,-1],axis=1).tolist())
    h,z = [times(np.array(runs[k]['curve'])) for k in ('live','fresh')]
    speed['saved'] = paired((z[1:]-h[1:]).mean(0))
    r = runs['live']['retention']
    f = np.stack([np.maximum(0,np.array(r[t][t])-np.min([a[t] for a in r[t:]],axis=0))
                  for t in range(3)])
    speed['max_drop_by_stage'] = f.mean(1).tolist()
    speed['all_pass'] = int((np.array(r[-1])>=.8).all(0).sum())
    for scenario in panels['live']:
        s = {}
        for mode, panel in panels.items():
            row = panel[scenario]
            target = panels['live'][scenario]
            pred = [int(p,16) for p in row['decisions']]
            ref = [int(p,16) for p in target['decisions']]
            s[mode] = {k:float(np.mean(v)) for k,v in row.items() if k!='decisions'}
            s[mode]['changed'] = sum((p^q).bit_count() for p,q in zip(pred,ref))
            s[mode]['live_minus_hit'] = paired(np.subtract(target['hit'],row['hit']))
            s[mode]['live_minus_route'] = paired(np.subtract(target['route'],row['route']))
        bench[scenario] = s
    result = dict(source=sha256(source).hexdigest(),online=online, speed=speed, bench=bench)
    (RESULTS/'jetty_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for mode,row in online.items():
        print(mode,*(round(row[k],4) for k in ('route','accuracy','step','inference_ms','learning_ms')),
              row['grad'],row['gain_grad'])
    print(speed)
    for sc,b in bench.items():
        print(sc,[(k,round(v['route'],3),round(v['hit'],4)) for k,v in b.items()])


if __name__=='__main__':
    main()
