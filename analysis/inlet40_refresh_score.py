"""E40D patrol comparison against the same E40B students and untouched exams."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis import inlet40_change_score as old
from experiments import inlet40_refresh as run
from mqr.studies.inlet40_change import PRICE, require

OUT = run.env.DATA/'inlet40_refresh_score.json'


def replay(s: int,logs: dict,exam: tuple) -> dict:
    tasks = run.prior.syllabus(s)
    paths = {m:old.Track(tasks) for m in (*run.ARMS,'same')}
    shadow = run.Patrol('recent')
    for mode in run.ARMS:
        def record(i,phase,pupil,*args):
            paths[mode].record(i,phase,pupil,*args)
            if mode=='watch':
                if phase=='begin':
                    shadow.begin(tasks[i][1],run.timing(s,i))
                elif phase=='end':
                    shadow.seal()
                else:
                    shadow.update(*args)
                paths['same'].record(i,phase,shadow,*args)
        run.rollout(s,mode,saved=logs[mode],observer=record)
        direct = old.Track(tasks)
        run.rollout(s,mode,saved=logs[mode],direct=True,observer=direct.record)
        for a,b in zip(direct.paths+direct.archive,paths[mode].paths+paths[mode].archive,strict=True):
            np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-8)
        g = logs[mode]['games']
        for game in g:
            old.ref.verify_game(game,exam)
        for i,r in enumerate(logs[mode]['lessons']):
            j = 2*i+i//3
            events = g[j]['events']+g[j+1]['events']
            assert all(e['buy']==(e['gain']>=PRICE or k==r['slot']) for k,e in enumerate(events))
            assert r['extra']==(events[r['slot']]['gain']<PRICE)
    rows = {}
    for m,path in paths.items():
        require(min(path.slack,default=0.)>=-1.e-8,'margin')
        row = old.grade(path,tasks,exam)
        row['guard'] = np.array([len(path.anchors),len(path.slack),0],np.int64)
        rows[m] = row
    return rows


def batch(job: tuple) -> list:
    ids,keys = job
    exam = old.exam_for(old.panel.load())
    return [replay(s,run.run.load(s,keys,run.DIR),exam) for s in ids]


def main() -> None:
    keys = run.inputs()
    with ProcessPoolExecutor(3) as pool:
        jobs = [(run.SEEDS[i:i+6],keys) for i in (0,6,12)]
        rows = [row for group in pool.map(batch,jobs) for row in group]
    data = {m:{k:np.stack([r[m][k] for r in rows]) for k in rows[0][m]} for m in rows[0]}
    np.testing.assert_array_equal(data['watch']['paid'],data['same']['paid'])
    parent = json.loads(old.OUT.read_bytes())
    path = old.OUT.with_suffix('.npz')
    require(parent['exam']==old.ref.ref.digest(old.panel.BANK)
            and parent['arrays']==old.ref.ref.digest(path),'parent')
    with np.load(path,allow_pickle=False) as z:
        for m in ('bank','solo'):
            data[m] = {k:z[f'{m}_{k}'] for k in data['watch']}
    stats = old.summarize(data)
    for m in ('bank','solo'):
        assert stats['estimate'][m]==parent['estimate'][m]
    stats['watch_minus'] = old.summarize(dict(bank=data['watch'],solo=data['recent'],
                                              same=data['same']))['difference']
    logs = [run.run.load(seed,keys,run.DIR) for seed in run.SEEDS]
    stats['ledger'] = {m:old.ref.account(logs,m) for m in run.ARMS}
    stats['recovery'] = {}
    for m,ledger in stats['ledger'].items():
        ledger['extra'] = sum(r['extra'] for a in logs for r in a[m]['lessons'])
        ledger['engine_calls'] = sum(e['calls'] for a in logs for g in a[m]['games'] for e in g['events'])
        late = stats['estimate'][m]['late']
        stats['recovery'][m] = late['gain'][1]>0. and stats['observed'][m]['late']['learned']>0
    stats['checks'] = {m:r['guard'].sum(0).tolist() for m,r in data.items()}
    stats['cases'] = {str(s):old.ref.ref.digest(run.DIR/f'{s}.json') for s in run.SEEDS}
    stats['exam'] = parent['exam']
    old.first.save(OUT,stats,data)
    print(stats['recovery'])


if __name__=='__main__':
    main()
