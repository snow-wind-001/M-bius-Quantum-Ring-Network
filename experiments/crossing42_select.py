"""E42C. Same ordered public menus, only the chosen comparison is returned per request."""
from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import torch

from analysis import crossing42_stream as stream
from experiments import crossing42_run as run
from mqr.studies.crossing42_select import L,R,choose
from mqr.studies.crossing42_student import Student
from mqr.studies.strait41_alias import UNIFORM

SEEDS = tuple(range(42201,42219))
OUT = run.env.DATA/'crossing42_select.json'
CACHE = run.env.DATA/'crossing42_select_source.npz'
# name, selector input, update input, acquisition rule, reset
ARMS = [('bank',1,1,'info',False),('solo',1,1,'info',True),('ff',0,0,'info',False),
        ('fr',0,1,'info',False),('rf',1,0,'info',False),('risk',1,1,'risk',False),
        ('reset',1,1,'risk',True),('first',1,1,'first',False)]


def develop() -> tuple:
    rows = run.fit.old.data.load('dev')
    points = np.array([row['points'] for row in rows])
    source = stream.old.space
    if not CACHE.exists():
        net = run.Predictor('rank','cuda')
        x = torch.tensor(np.stack([run.fit.old.tape.encode(row['history']) for row in rows]),device='cuda')
        y = np.concatenate([net.forecast(block)[1].mean(0) for block in x.split(30)])
        old = np.stack([source.prior(row['history']) for row in rows])
        with CACHE.open('xb') as f:
            np.savez_compressed(f,original=old,rank=y,points=points,
                                weights=np.array(list(net.fingerprints.values())))
    with np.load(CACHE,allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['points'],points)
        values = np.stack([source.fields(saved[k],points) for k in ('original','rank')])
        fits = json.loads((run.fit.OUT/'crossing42_fit_rank.json').read_bytes())
        assert list(saved['weights'])==[fits['models'][str(s)]['final'] for s in run.fit.old.SEEDS]
    truth = source.fields(np.array([row['ownership'] for row in rows]),points,True)
    def answer(row: int, task: tuple, pair: int) -> int:
        v = truth[run.env.AXES.index(task[:2]),row]*task[2]
        i,j = L[pair],R[pair]
        return int(v[j]>v[i] or (v[i]==v[j] and points[row,j]<points[row,i]))
    return values,points,answer


def path(seed: int, spec: tuple, pool: tuple, language: dict, prescribed=None) -> tuple:
    name,ask,learn,mode,reset = spec
    student = Student('solo' if reset else 'bank')
    values,points,answer = pool
    rng = random.Random(f'development/{seed}')
    rows = [3*n+rng.randrange(3) for n in rng.sample(range(120),45)]
    transcript = np.zeros((9,5,3),int)
    trace = stream.Trace()
    first_error = 0.
    for i,(truth,(axis,nick,cue)) in enumerate(run.tasks(seed)):
        student.begin(nick)
        trace.observe('begin',student)
        prior = student.shared[nick].copy()
        other = language[cue]
        index = [3*j+other if axis==0 else 3*other+j for j in range(3)]
        for h in range(5):
            row = rows[5*i+h]
            menu = values[:,:,row,:][:,index,:].transpose(0,2,1)
            pair = choose(menu[ask],student.post,mode) if prescribed is None else prescribed[i,h,1]
            bit = answer(row,truth,pair) if prescribed is None else int(prescribed[i,h,2])
            transcript[i,h] = (row,pair,bit)
            if prescribed is not None:
                assert row==prescribed[i,h,0]
            gap = menu[learn,R[pair]]-menu[learn,L[pair]]
            student.update(gap,bit)
            trace.observe('paid',student)
            if h==0:
                first_error = max(first_error,float(np.abs(student.shared[nick]-(.997*prior+.003*UNIFORM)).max()))
        student.seal()
        trace.observe('end',student)
    assert first_error<1.e-12
    return trace,transcript,first_error


def contrast(data: dict, weights: dict) -> list:
    """Paired 2,500 draws of a fixed linear contrast in mean terminal accuracy."""
    sums = sum(weight*data[key]['hits'][:,:,-1].astype(float) for key,weight in weights.items())
    mean = sums.mean(1)/360.
    rng = np.random.default_rng(380013)
    def draws(n):
        return rng.multinomial(n,np.full(n,1./n),2500)/n
    people,openings = draws(len(mean)),draws(mean.shape[1])
    delta = ((people@mean)*openings).sum(1)
    return [float(mean.mean()),*np.quantile(delta,[.025,.975]).tolist()]


def main() -> None:
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    source = develop()
    words = run.env.lang.load()
    archive = []
    maximum = 0.
    for seed in SEEDS:
        paths = {}
        for spec in ARMS:
            trace,log,error = path(seed,spec,source,words)
            paths[spec[0]] = trace,log
            maximum = max(maximum,error)
        same,records,error = path(seed,ARMS[1],source,words,paths['bank'][1])
        np.testing.assert_array_equal(records,paths['bank'][1])
        paths['same'] = same,records
        archive.append(paths)
    # Finish all student decisions before opening the E42 online panel.
    exam = stream.exam()
    tasks = [run.tasks(seed) for seed in SEEDS]
    data = {}
    for key in archive[0]:
        reports = [stream.grade(a[key][0],t,exam,key,words) for a,t in zip(archive,tasks,strict=True)]
        data[key] = {field:np.stack([r[field] for r in reports]) for field in reports[0]}
        data[key]['records'] = np.stack([a[key][1] for a in archive])
        assert np.all(data[key]['paid']==5)
        if key!='bank':
            np.testing.assert_array_equal(data[key]['records'][...,0],data['bank']['records'][...,0])
        print(key,int((data[key]['hits'][:,:,-1].sum(2)>=34560).sum()),flush=True)
    stats = stream.old.summarize(data)
    stats['diagnostic'] = stream.breakdown(data,tasks,words)
    stats['first_error'] = maximum
    stats['contrasts'] = {name:contrast(data,coeffs) for name,coeffs in {
        'question':dict(bank=.5,fr=-.5,rf=.5,ff=-.5),
        'update':dict(bank=.5,fr=.5,rf=-.5,ff=-.5),
        'interaction':dict(bank=1.,fr=-1.,rf=-1.,ff=1.),
        'query_fixed_original':dict(rf=1.,ff=-1.),
        'query_fixed_rank':dict(bank=1.,fr=-1.),
        'update_fixed_original':dict(fr=1.,ff=-1.),
        'update_fixed_rank':dict(bank=1.,rf=-1.),
        'risk_transfer':dict(risk=1.,reset=-1.)}.items()}
    expected = stats['difference']['fr']['all']['end']
    np.testing.assert_allclose(expected,stats['contrasts']['query_fixed_rank'],atol=1.e-12)
    stats['sources'] = {str(p):run.fit.old.digest(p) for p in (
        Path('experiments/crossing42_select.py'),Path('mqr/studies/crossing42_select.py'),
        Path('analysis/crossing42_select_plan.md'),Path('analysis/crossing42_stream.py'),
        CACHE,run.fit.old.data.HOLD,stream.SOURCE,stream.panel.PATHS['online'])}
    stream.old.inlet40_score.save(OUT,stats,data)
    print(stats['contrasts'])


if __name__=='__main__':
    main()
