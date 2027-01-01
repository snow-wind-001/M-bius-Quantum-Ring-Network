"""E41D paired accounting under an unannounced change and return of nickname meanings."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from analysis import strait41_alias_score as old
from experiments import strait41_return as run, strait41_return_panel as panel
from mqr.studies.strait41_return import ARMS, Reader

OUT = run.env.DATA / 'strait41_return_score.json'
DIGEST = old.space.fit.digest


def record(tasks: list, path: old.Pathway, views: dict | None = None):
    """Audit actual recalls separately from the raw shared parameter."""
    def step(k, phase, actor, *args):
        if phase=='begin':
            path.tracks.append([actor.p.copy()])
        elif phase=='paid':
            path.tracks[k].append(actor.p.copy())
        else:
            path.returns.append(np.stack([actor.recall(i) for i in range(k+1)]))
            np.testing.assert_allclose(path.returns[-1][-1],path.tracks[k][-1],atol=1.e-9,rtol=0.)
            if views:
                fixed = np.stack([actor.read(i)[:3] for i in range(k+1)])
                shared = np.stack([actor.shared[key] for key in actor.aliases])
                views['fixed'].returns.append(fixed)
                views['half'].returns.append(.5*(fixed+shared))
        for j in range(len(actor.aliases)):
            item = actor.read(j)
            if item[-1]>1.e-9:
                path.checks.append(float(actor.recall(j)@item[3:6]-1.5*item[-1]))
                if phase=='end' and j==k:
                    path.anchors.append(j)
    return step


def replay(seed: int, logs: dict) -> dict:
    tasks = run.tasks(seed)
    traces = {name:old.Pathway(tasks) for name in (*ARMS,'same','cool','half','fixed','raw')}
    others = {'same':Reader('solo'),'cool':Reader('fade')}
    shadows = {key:record(tasks,traces[key]) for key in others}
    main = record(tasks,traces['bank'],{name:traces[name] for name in ('fixed','half')})
    direct = record(tasks,traces['raw'])
    def observe(k,phase,actor,*args):
        main(k,phase,actor,*args)
        for key,s in others.items():
            if phase=='begin':
                s.begin(tasks[k][1][1])
            elif phase=='paid':
                s.update(*args)
            else:
                s.seal()
            shadows[key](k,phase,s,*args)
    for m in ARMS:
        run.rollout(seed,m,saved=logs[m],observer=observe if m=='bank' else record(tasks,traces[m]))
        assert logs[m]['guard']['checks']==len(traces[m].checks)
    run.rollout(seed,'bank',saved=logs['bank'],direct=True,observer=direct)
    raw = traces.pop('raw')
    for a,b in zip(raw.tracks+raw.returns,traces['bank'].tracks+traces['bank'].returns,strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-9,rtol=0.)
    for name in ('fixed','half'):
        traces[name].tracks = traces['bank'].tracks
    return traces


def batch(job: tuple) -> list:
    seeds,keys = job
    exam = panel.load()
    pts = np.array([r['points'] for r in exam])
    truth = old.space.fields(np.array([r['ownership'] for r in exam]),pts,True)
    priors = np.stack([old.space.prior(r['history']) for r in exam])
    cases = old.space.fields(priors,pts),old.space.picks(truth,pts,True),pts
    seen = {run.env.restore(r['history'][:len(r['history'])-4*t]).position_key()
            for r in exam for t in range(3)}
    result = []
    for seed in seeds:
        logs = run.base.run.load(seed,keys,run.DIR)
        for m in ARMS:
            for game in logs[m]['games']:
                old.sound39_score.verify_game(game,(seen,))
        traces = replay(seed,logs)
        row = {}
        for name in (*traces,'prior','given'):
            row[name] = old.grade(traces.get(name,traces['bank']),run.tasks(seed),cases,name)
        for name in ARMS[1:]:
            np.testing.assert_array_equal(row[name]['hits'][:3],row['bank']['hits'][:3])
        for name in ('half','fixed'):
            np.testing.assert_array_equal(row[name]['hits'],row['bank']['hits'])
        result.append(row)
        print(seed,flush=True)
    return result


def coverage(lessons: list) -> dict:
    repeated,opposite = 0,0
    for rows in lessons:
        past = {}
        for target,(axis,key,word) in rows:
            pair = (key,target[1-axis])
            if pair in past:
                repeated += 1
                opposite += int(past[pair]!=target[axis])
            past[pair] = target[axis]
    return dict(repeated=repeated,changed_meaning=opposite)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--check-first',action='store_true')
    args = cli.parse_args()
    keys = run.sources()
    if args.check_first:
        batch((run.SEEDS[:1],keys))
        return
    with ProcessPoolExecutor(3) as pool:
        rows = [r for chunk in pool.map(batch,[(run.SEEDS[i:i+6],keys) for i in (0,6,12)])
                for r in chunk]
    data = {arm:{k:np.stack([r[arm][k] for r in rows]) for k in rows[0][arm]} for arm in rows[0]}
    results = old.summarize(data)
    results['gates'] = old.sound39_score.ref.gates(results)
    fade = results['difference']['fade']
    late = fade['late']
    results['retrieval'] = dict(end=late['end'][1]>0.,stable=late['stable'][2]<0.,
                                cost=late['cost'][2]<=0.,old=fade['all']['worst'][2]<.005)
    results['open_minus_hard'] = old.summarize(
        dict(bank=data['open'],solo=data['hard']))['difference']['solo']
    cases = [run.tasks(seed) for seed in run.SEEDS]
    results['coverage'] = coverage(cases)
    results['diagnostic'] = old.diagnostic(data,cases)
    results['guards'] = {m:row['guard'].sum(0).tolist() for m,row in data.items()
                         if m in (*ARMS,'cool','same')}
    logs = [run.base.run.load(s,keys,run.DIR) for s in run.SEEDS]
    results['ledger'] = {}
    for name in ARMS:
        item = old.sound39_score.account(logs,name)
        item['calls'] = sum(e['calls'] for log in logs for g in log[name]['games'] for e in g['events'])
        item['clips'] = sum(log[name]['guard']['clips'] for log in logs)
        item['min_ratio'] = min(log[name]['guard']['ratio'] for log in logs)
        results['ledger'][name] = item
    results['cases'] = {str(s):DIGEST(run.DIR/f'{s}.json') for s in run.SEEDS}
    results['sources'] = {p.name:DIGEST(p) for p in [Path(__file__),panel.OUT,Path(old.__file__)]}
    old.inlet40_score.save(OUT,results,data)
    print(results['gates'],results['retrieval'])


if __name__=='__main__':
    main()
