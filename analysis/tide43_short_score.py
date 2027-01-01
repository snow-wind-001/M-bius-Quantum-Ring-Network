"""E43C. Common-budget comparison with autonomous longer interactions as controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from analysis import tide43_switch_score as parent, tide43_intervals
from experiments import tide43_short as run
from mqr.studies.tide43_short import actor

ref,base,shared = parent.ref,parent.base,parent.main_score
OUT = ref.env.DATA/'tide43_short.json'


def traces(name: str, tasks: list, log: dict) -> dict:
    """Verify all source weights and the reduced action/update rule from the raw inputs."""
    current = actor(name)
    out = {key:base.Trace(key) for key in (('safe',) if name=='solo' else ('safe','half','fixed'))}
    def observe(phase):
        for trace in out.values():
            trace.observe(phase,current)
    for i,(_,(_,nickname,_)) in enumerate(tasks):
        current.begin(nickname)
        observe('begin')
        row = log['lessons'][i]
        if name!='solo':
            np.testing.assert_allclose(current.credit,row['start'],rtol=0.,atol=1.e-10)
        for game in log['games']:
            if game['idx']!=i or game['review']:
                continue
            for e in game['events']:
                x = np.asarray(e['x'])
                ij,act,buy,_ = current.choose(x,e['points'])
                assert (ij,act,buy)==(e['ij'],e['act'],e['buy'])
                if buy:
                    current.update(x[ij[1]]-x[ij[0]],e['bit'])
                    observe('paid')
        assert 2<=row['paid']==len(current.cards)<=4
        np.testing.assert_allclose(current.post,row['post'],rtol=0.,atol=1.e-10)
        current.seal()
        if name!='solo':
            np.testing.assert_allclose(current.credit,row['end'],rtol=0.,atol=1.e-10)
        observe('end')
    return out


def compare(data: dict, logs: list, words: dict, env: str) -> dict:
    syllabus = [run.tasks(s,env=='shift') for s in run.SEEDS]
    stats = base.old.summarize(data)
    arms = tuple(k for k in data if k not in ('half','fixed','bank'))
    tide43_intervals.verify(data,arms,stats)
    stats['gates'] = {m:shared.checks(m,stats) for m in arms}
    stats['diagnostic'] = base.breakdown(data,syllabus,words)
    records = [dict(bank=g[env],solo=g['solo']) for g in logs]
    stats['ledger'] = {m:base.account(records,m,syllabus) for m in ('bank','solo')}
    if env=='shift':
        stats['ledger']['solo']['guard'].pop('reversed')
    diff = stats['difference']['long']['all']
    stats['short_benefit'] = dict(cost=stats['cumulative']['long'][-1][2]<0.,
        score=diff['end'][1]>-.01,held=diff['held'][1]>=-.05,old=diff['worst'][2]<.005)
    for arm in ('bank','solo'):
        stats['ledger'][arm]['payments'] = np.bincount(data[arm]['paid'].ravel(),minlength=5)[2:].tolist()
    return stats


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait',type=int,default=0)
    deadline = time.monotonic()+cli.parse_args().wait
    def ready(paths):
        while not all(p.exists() for p in paths):
            if time.monotonic()>=deadline:
                raise FileNotFoundError([str(p) for p in paths if not p.exists()])
            time.sleep(3)
    keys = run.sources()
    words = ref.env.lang.load()
    seen = set()
    for part in ('exam','online'):
        for row in shared.tide43_score.panel.load(part):
            hist = row['history']
            for n in (8,len(hist),len(hist)-4,len(hist)-8):
                seen.add(parent.canonical(ref.env.restore(hist[:n])))
    exam = shared.exam()
    files = [Path(__file__),Path(parent.__file__),Path(tide43_intervals.__file__),Path(shared.__file__),
             Path(run.__file__),Path('analysis/tide43_short_plan.md'),shared.tide43_score.ARCHIVE,
             parent.OUT,parent.OUT.with_suffix('.npz')]
    rows,logs = [],[]
    for seed in run.SEEDS:
        paths = [run.DIR/f'{seed}_{k}.json' for k in run.ARMS]
        ready(paths)
        files.extend(paths)
        log = {m:run.load(seed,m,keys) for m in run.ARMS}
        result = {}
        for m,entry in log.items():
            parent.validate(entry['games'],seen)
            tasks = run.tasks(seed,m=='shift')
            for kind,trace in traces(m,tasks,entry).items():
                key = m if kind=='safe' else m+'_'+kind
                result[key] = base.grade(trace,tasks,exam,kind,words)
            np.testing.assert_array_equal(result[m]['hits'][:3],result['stable']['hits'][:3])
        for x,y in zip(log['shift']['games'][:7],log['solo']['games'][:7],strict=True):
            assert x['history']==y['history']
        rows.append(result)
        logs.append(log)
        print(seed,flush=True)
    ready([parent.OUT])
    saved = parent.OUT.with_suffix('.npz')
    assert parent.digest(saved)==json.loads(parent.OUT.read_bytes())['arrays']
    arrays,stats = {},{}
    with np.load(saved,allow_pickle=False) as earlier:
        for env in ('stable','shift'):
            prefix = 'stable_' if env=='stable' else ''
            data = {m:{k:np.stack([r[key][k] for r in rows]) for k in ('paid','hits','old')}
                    for m,key in [('bank',env),('solo','solo'),('half',env+'_half'),('fixed',env+'_fixed')]}
            for name,model in [('long','bank'),('latest','latest'),('long_reset','solo'),('vote','vote')]:
                if name=='vote' and env=='shift':
                    continue
                data[name] = {k:earlier[prefix+model+'_'+k] for k in ('paid','hits','old')}
            stats[env] = compare(data,logs,words,env)
            print(env,stats[env]['short_benefit'],stats[env]['gates']['solo'],flush=True)
            arrays.update({env+'_'+k:v for k,v in data.items()})
    stats['sources'] = {str(p):parent.digest(p) for p in files}
    base.old.inlet40_score.save(OUT,stats,arrays)


if __name__=='__main__':
    main()
