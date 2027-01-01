"""E41C matched-answer diagnostics. No new game, no call to the teacher."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from analysis import strait41_alias_score as study
from analysis.estuary38_stats import summarize
from mqr.studies.strait41_space import infer

space, run = study.space, study.run
fit = space.fit
OUT = run.env.DATA / 'strait41_exchange.json'
CACHE = run.env.DATA / 'strait41_exchange_maps.npz'


def receipts(logs: list) -> list:
    """Extract the public prefix before each paid action, never using review answers."""
    rows = []
    for seed,log in zip(run.SEEDS,logs,strict=True):
        for game in log['games']:
            if game['review']:
                continue
            for depth,event in zip(run.env.TIMES,game['events'],strict=True):
                if event['buy']:
                    assert game['history'][depth] == event['points'][event['ij'][event['act']]]
                    rows.append(dict(seed=seed,i=game['idx'],history=game['history'][:depth],
                                     points=event['points'],pair=event['ij'],answer=event['bit']))
    return rows


def teaching_maps(rows: list, record: dict) -> tuple:
    """A student alternative may use public histories only; the behavior policy is fixed."""
    prior = np.stack([space.prior(r['history']) for r in rows])
    if not CACHE.exists():
        assert fit.provenance() == record['inputs']
        x = torch.tensor(np.stack([fit.tape.encode(r['history']) for r in rows]),device='cuda')
        predictions = []
        for seed in fit.SEEDS:
            net = fit.load_model(f'full_{seed}',record['models'],'cuda')
            pred = torch.cat([infer(net,batch) for batch in x.split(90)])
            predictions.append(pred.cpu().numpy().astype(float))
        with CACHE.open('xb') as f:
            np.savez_compressed(f,full=np.mean(predictions,axis=0),fit=fit.digest(fit.OUT),
                                scores=fit.digest(study.OUT))
    with np.load(CACHE,allow_pickle=False) as z:
        assert z['fit']==fit.digest(fit.OUT) and z['scores']==fit.digest(study.OUT)
        return prior,z['full']


def learn(tasks: list, cards: list, policy: str) -> tuple:
    """Follow actual receipts using either posterior updates or three counters per label."""
    path = study.Pathway(tasks)
    student = study.Lexicon('bank' if policy=='vote' else policy)
    counters = {}
    steps = []
    for j,(_,(_,key,_)) in enumerate(tasks):
        student.begin(key)
        path.record(j,'begin',student)
        for d,answer,tie in cards[j]:
            if policy == 'vote':
                count = counters.setdefault(key,np.zeros(3,int))
                count += np.where(abs(d)<=1.e-12,tie,d>0.)==answer
                winner = count==count.max()
                student.shared[key] = winner / winner.sum()
                # Recording only. No constraint is used to choose the voting update.
                student.cards.append((2*answer-1)*d)
            else:
                steps.append(student.update(d,answer))
            path.record(j,'paid',student)
        student.seal()
        path.record(j,'end',student)
    return path,steps


def main() -> None:
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    scores = json.loads(study.OUT.read_bytes())
    keys = run.sources()
    logs = [run.base.run.load(seed,keys,run.DIR)['bank'] for seed in run.SEEDS]
    rows = receipts(logs)
    assert len(rows)==scores['ledger']['bank']['paid'][1]
    points = np.array([r['points'] for r in rows])
    pri,cnn = [space.fields(v,points) for v in teaching_maps(rows,json.loads(fit.OUT.read_bytes()))]
    lang = run.env.lang.load()
    assigned = [run.tasks(seed) for seed in run.SEEDS]
    grouped = {s:([[] for _ in range(9)],[[] for _ in range(9)]) for s in run.SEEDS}
    for n,r in enumerate(rows):
        seed,j = r['seed'],r['i']
        axis,_,cue = assigned[run.SEEDS.index(seed)][j][1]
        ids = [3*k+lang[cue] if axis==0 else 3*lang[cue]+k for k in range(3)]
        a,b = r['pair']
        for bucket,v in zip(grouped[seed],(pri,cnn),strict=True):
            d = v[ids,n,b]-v[ids,n,a]
            bucket[j].append((d,r['answer'],bool(points[n,b]<points[n,a])))
    traces,ledger = [],{}
    for seed,tasks in zip(run.SEEDS,assigned,strict=True):
        entry = {}
        for which,group in enumerate(grouped[seed]):
            for policy in ('vote','bank','solo','free'):
                key = ('dense_' if which else '')+policy
                entry[key],steps = learn(tasks,group,policy)
                ledger.setdefault(key,[]).extend(steps)
        traces.append(entry)
    # No exam data or scores enter the above re-learning steps.
    exams = study.panel.load()
    pts = np.array([r['points'] for r in exams])
    labels = space.picks(space.fields(np.array([r['ownership'] for r in exams]),pts,True),pts,True)
    with np.load(run.env.DATA/'strait41_alias_maps.npz',allow_pickle=False) as z:
        assert z['fit']==fit.digest(fit.OUT) and z['exam']==fit.digest(study.panel.OUT)
        views = (space.fields(np.stack([space.prior(r['history']) for r in exams]),pts),
                 space.fields(z['full'],pts))
    cells = []
    for tasks,path in zip(assigned,traces,strict=True):
        item = {}
        for key,trace in path.items():
            idx = int(key.startswith('dense_'))
            kind = 'free' if key.endswith(('free','vote')) else 'bank'
            item[key] = study.grade(trace,tasks,(views[idx],labels,pts),kind)
        item['dense_read'] = study.grade(path['bank'],tasks,(views[1],labels,pts),'bank')
        item['new_updates'] = study.grade(path['dense_bank'],tasks,(views[0],labels,pts),'bank')
        cells.append(item)
    arms = {k:{m:np.stack([r[k][m] for r in cells]) for m in cells[0][k]} for k in cells[0]}
    path = study.OUT.with_suffix('.npz')
    assert fit.digest(path) == scores['arrays']
    with np.load(path, allow_pickle=False) as z:
        for name,other in [('bank','bank'),('solo','same'),('free','free'),('dense_read','dense')]:
            for field in ('paid','hits','old'):
                np.testing.assert_array_equal(arms[name][field],z[other+'_'+field])
        for m in ('prior','dense_prior','dense_given'):
            arms[m] = {k:z[m+'_'+k] for k in arms['bank']}
    stats = summarize(dict(bank=arms['dense_bank'],solo=arms['dense_solo'],vote=arms['dense_vote'],
                           free=arms['dense_free'],read=arms['dense_read'],original=arms['bank'],
                           prior=arms['dense_prior'],given=arms['dense_given']))
    contrasts = summarize(dict(bank=arms['bank'],solo=arms['solo'],vote=arms['vote'],
                               updates=arms['new_updates'],free=arms['free']))
    info = dict(diagnostic=study.diagnostic(arms,assigned),dense=stats['estimate'],
                dense_minus=stats['difference'],original=contrasts['estimate'],
                original_minus=contrasts['difference'],gates=study.sound39_score.ref.gates(stats),
                payments=len(rows),observed=stats['observed'],common=stats['common_low']['solo'],
                guards={k:a['guard'].sum(0).tolist() for k,a in arms.items() if k in ledger},
                steps={k:dict(projected=sum(v[2] for v in t),nonzero=sum(v[0]>1.e-12 for v in t),
                              mean=float(np.mean([v[0] for v in t]))) for k,t in ledger.items() if t})
    info['inputs'] = {p.name:fit.digest(p) for p in (Path(__file__),study.OUT,CACHE,
                      Path(__file__).with_name('strait41_exchange_plan.md'))}
    study.inlet40_score.save(OUT,info,arms)
    for k in info['diagnostic']:
        print(k,info['diagnostic'][k]['all'])


if __name__=='__main__':
    main()
