"""E43. Crossed assessment and same-reply diagnostics of autonomous students."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis import crossing42_stream as base, crossing42_transfer as transfer, tide43_score
from experiments import tide43_run as run
from mqr.studies.crossing42_compact import Compact

OUT = run.env.DATA/'tide43_stream.json'
digest = tide43_score.base.fit.old.digest


def exam() -> tuple:
    raw = tide43_score.panel.load('online')
    src = json.loads(tide43_score.OUT.read_bytes())['sources']
    for path in (tide43_score.panel.PATHS['online'],tide43_score.ARCHIVE):
        assert digest(path)==src[path.name]
    points = np.array([r['points'] for r in raw])
    with np.load(tide43_score.ARCHIVE,allow_pickle=False) as archive:
        ordinary = base.old.space.fields(archive['online_more_scores'],points)
    teacher = base.old.space.fields(np.array([r['ownership'] for r in raw]),points,True)
    answers = {s:base.old.space.picks(s*teacher,points,True) for s in (1,-1)}
    clipped = ordinary.copy()
    clipped[3:6] = clipped[6:] = ordinary[:3]
    seen = {run.env.restore(r['history'][:len(r['history'])-4*t]).position_key()
            for r in raw for t in range(3)}
    return ordinary,clipped,answers,points,seen


def traces(seed: int, logs: dict) -> dict:
    """Rebuild actors before allowing the scoring process to access held-out cases."""
    names = [v[1] for _,v in run.tasks(seed)]
    out = {k:base.Trace() for k in (*run.ARMS,'direct','same','cross','on_vote')}
    out.update(half=base.Trace('half'),fixed=base.Trace('fixed'))
    replies = {m:[[] for _ in names] for m in run.ARMS}
    for m,s in (('bank','same'),('solo','cross'),('vote','on_vote'),('direct',None)):
        shadow = Compact('solo' if s=='same' else 'bank')
        def observe(i,phase,student,*args):
            out[m].observe(phase,student)
            if not s:
                return
            if m=='bank':
                for k in ('half','fixed'):
                    out[k].observe(phase,student)
            if phase=='begin':
                shadow.begin(names[i])
            elif phase=='paid':
                replies[m][i].append(args)
                shadow.update(*args[:2])
            else:
                shadow.seal()
            out[s].observe(phase,shadow)
        run.rollout(seed,m,saved=logs['bank' if m=='direct' else m],observer=observe)
    for a,b in [('bank',out.pop('direct')),('vote',base.vote(replies['vote'],names))]:
        for v,w in zip(out[a].tracks+out[a].old,b.tracks+b.old,strict=True):
            np.testing.assert_allclose(v,w,rtol=0.,atol=1.e-9)
    out['counter'] = base.vote(replies['bank'],names)
    out.update(no_history=out['bank'],exact=out['bank'])
    return out


def checks(arm: str, stats: dict) -> dict:
    """The same predeclared nine tests, replacing only the comparator."""
    paired = {k:{'solo':stats[k][arm]} for k in ('difference','cumulative','common_low')}
    return base.old.sound39_score.ref.gates(dict(estimate=stats['estimate'],**paired))


def score(seed: int, logs: dict, cases: tuple, words: dict) -> dict:
    for arm in run.ARMS:
        for game in logs[arm]['games']:
            base.old.sound39_score.verify_game(game,cases)
    ordered = traces(seed,logs)
    syllabus = run.tasks(seed)
    rows = {m:base.grade(trace,syllabus,cases,m,words) for m,trace in ordered.items()}
    for key,row in rows.items():
        if key!='exact':
            np.testing.assert_array_equal(row['hits'][:,0],rows['bank']['hits'][:,0])
    for a,b in [('bank','same'),('vote','on_vote'),('bank','counter'),('solo','cross')]:
        np.testing.assert_array_equal(rows[a]['paid'],rows[b]['paid'])
    for k in ('half','fixed'):
        np.testing.assert_array_equal(rows[k]['hits'],rows['bank']['hits'])
    np.testing.assert_array_equal(rows['bank']['hits'][:3],rows['solo']['hits'][:3])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--first',action='store_true')
    args = parser.parse_args()
    keys = run.sources()
    seeds = run.SEEDS[:1] if args.first else run.SEEDS
    words = run.env.lang.load()
    logs = [run.base.run.load(s,keys,run.DIR) for s in seeds]
    cases = exam()
    rows = []
    for seed,log in zip(seeds,logs,strict=True):
        rows.append(score(seed,log,cases,words))
        print(seed,flush=True)
    if args.first:
        return
    data = {m:{k:np.stack([r[m][k] for r in rows]) for k in rows[0][m]} for m in rows[0]}
    tasks = [run.tasks(seed) for seed in seeds]
    stats = base.old.summarize(data)
    stats['gates'] = {m:checks(m,stats) for m in ('solo','vote')}
    stats['ledger'] = {m:base.account(logs,m,tasks) for m in run.ARMS}
    stats['diagnostic'] = base.breakdown(data,tasks,words)
    stats['sweep'] = transfer.sweep(data)
    stats['effects'] = transfer.estimates(data,tasks)
    stats['files'] = {str(s):digest(run.DIR/f'{s}.json') for s in seeds}
    stats['sources'] = {p.name:digest(p) for p in (
        tide43_score.OUT,tide43_score.ARCHIVE,Path(__file__),Path(base.__file__),Path(transfer.__file__),
        Path('analysis/estuary38_stats.py'),Path('analysis/estuary38_score.py'),
        Path('analysis/tide43_plan.md'),Path('analysis/results/tide43_panel_audit.json'))}
    base.old.inlet40_score.save(OUT,stats,data)
    print(stats['gates'])


if __name__=='__main__':
    main()
