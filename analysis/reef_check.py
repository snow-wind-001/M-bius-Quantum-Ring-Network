"""Reconcile program accuracy, terminal projections, conditional speed and full price."""
from hashlib import sha256
import json

import numpy as np

from analysis.dune_all_check import compare, paired, series
from analysis.dune_consensus_check import speed
from experiments import reef_study as study


def verify(module, name: str, targets: tuple, main: str) -> dict:
    data = json.loads(module.FILE.read_bytes())
    grid = study.base.paper(module.PAPER)
    assert data['inputs']==module.inputs() and np.array_equal(data['scores'],grid)
    assert list(map(int,data['rows']))==list(module.SEEDS)
    res = dict(digest=sha256(module.FILE.read_bytes()).hexdigest(),games=0,
               off=float((grid-np.eye(32)).max()),drift=0.)
    stats = {a:[] for a in module.ARMS}
    series_rows = {}
    for seed,row in data['rows'].items():
        courses,changes,connected = module.schedule(int(seed))
        assert set(row)==set(module.ARMS) | ({'fresh'} if name.startswith('stream') else set())
        for arm in module.ARMS:
            r = row[arm]
            raw = r['ledger']
            snap = r['snapshots']
            task = series(r,arm,courses,changes,connected,grid)
            assert task['total']==r['count']['paid'] and not task['wrong']
            assert np.isclose(sum(l['step'] for l in raw),r['path'])
            fresh = [l for l in raw if l['i']>=10 and not l['repeat']]
            target = np.array([x['code']//8 for x in fresh])
            pred = np.array([x['trace'][0]//8 for x in fresh])
            assert len(fresh)==71 and all(l['lag']==l['trace'][0]//8 for l in fresh)
            matched = np.array([x['probes'] for x in snap])==np.array(targets)
            acc = matched.mean(1)
            task.update(lag=(target==pred).mean(),exam=acc[-1],exam0=acc[0],
                        exam_drop=acc[0]-acc.min(),lost=(matched[0]&~matched.all(0)).sum(),
                        path=r['path'],updates=r['registered'],seconds=r['clock'][0],
                        play=r['clock'][1],train=r['clock'][2],slots=r['count']['slots']/r['count']['boards'])
            for j in range(4):
                task['exam'+str(j+1)+'_lag'] = matched[-1,np.array(targets)==j].mean()
                task['lag'+str(j+1)] = (target==pred)[target==j].mean()
            for i,x in enumerate(acc[1:] if len(acc)==10 else acc):
                task['blind'+str(i)] = x
            for j,chunk in enumerate(np.array_split(target==pred,4)):
                task['part'+str(j)] = chunk.mean()
            stats[arm].append(task)
            res['games'] += r['count']['boards']
            res['drift'] = max(res['drift'],r['drift'])
            series_rows.setdefault(seed,{})[arm] = {k:float(task[k]) for k in
                ('lag','exam','exam_drop','new_actions','total','new_paid','new_first','new_end')}
    diff = {}
    for arm in module.ARMS:
        if arm==main:
            continue
        d = compare(stats[main],stats[arm])
        d['all_gates'] = bool(d['passed'] and d['delta']['exceptions_actions'][1]>=-.03
                              and d['delta']['exceptions_all_actions'][1]>=-.03)
        d['speed'] = speed(data['rows'],main,arm,grid)
        diff[arm] = d
    res.update(stats={a:paired(r) for a,r in stats.items()},diff=diff,individual=series_rows)
    (study.OUT/f'reef_{name}.json').write_text(json.dumps(res,allow_nan=False,separators=(',',':'))+'\n')
    print(name,res['games'],res['drift'])
    for a,d in res['stats'].items():
        print(a,' '.join(f'{k} {d[k][0]:.4f}' for k in
              ('total','lag','new_first','new_actions','exam','exam_drop','new_end','new_unique')))
    for a,d in diff.items():
        print(a,d['all_gates'],' '.join(f'{k} {np.round(d["delta"][k],4)}' for k in
                                        ('total','lag','exam','new_actions')))
    return res


if __name__=='__main__':
    verify(study,'check',tuple(i for i,q in enumerate(study.EXAM) for _ in q),'metric')
