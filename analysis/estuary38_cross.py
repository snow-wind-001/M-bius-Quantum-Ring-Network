"""Post-hoc crossing of learner and paid trajectory, including the missing fourth cell."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import estuary38_general_score as general
from analysis import estuary38_score as ref
from analysis import estuary38_stats as stats

OUT = ref.env.DATA/'estuary38_cross.json'


def paired(data: dict, draws: int=2500) -> dict:
    """First letter indicates learner and second indicates source of logged evidence."""
    arms,n,b = stats._validate(data)
    rng = np.random.default_rng(stats.SEED)

    def weights(size):
        return np.vstack([np.ones(size),rng.multinomial(size,np.ones(size)/size,draws)])

    users,boards = weights(n),weights(b)
    result = {}
    for name,arm in arms.items():
        values = []
        for start in range(0,draws+1,64):
            batch = slice(start,start+64)
            cells = stats._cells(arm,boards[batch])
            values.append(np.stack([np.sum(users[batch,:,None]*cells[k],1)/n
                                    for k in ('end','stable')],axis=-1))
        result[name] = np.concatenate(values)
    a,b,c,d = [result[name] for name in ('bank','same','cross','solo')]
    diff = dict(total=a-d, learner=((a-b)+(c-d))/2, trajectory=((a-c)+(b-d))/2,
                on_bank=a-b,on_solo=c-d,interaction=(a-b)-(c-d))
    np.testing.assert_allclose(diff['learner']+diff['trajectory'],diff['total'],atol=1.e-13)
    return {stage:{metric:{name:stats._interval(value[:,group,i].mean(1))
                           for name,value in {**result,**diff}.items()}
                   for i,metric in enumerate(('end','stable'))}
            for stage,group in stats.STAGES.items()}


def study(hard: bool) -> dict:
    base = general.c if hard else ref.run
    seeds = base.scene.SEEDS if hard else ref.judge.SEEDS
    panel = ref.make_exam(base.scene.load() if hard else None)
    x,y,tie,_ = panel
    lang = base.env.lang.load()
    keys = base.inputs()
    source = general.NPZ if hard else ref.NPZ
    summary = json.loads(source.with_suffix('.json').read_bytes())
    assert ref.digest(source)==summary['arrays']
    fields = ('paid','old','hits')
    with np.load(source,allow_pickle=False) as src:
        data = {m:{k:src[f'{m}_{k}'] for k in fields} for m in ('bank','solo','same')}
    other,oracle = [],[]
    for i,seed in enumerate(seeds):
        logs = ref.run.load(seed,keys,base.DIR)
        tasks = base.scene.tasks(seed) if hard else ref.judge.syllabus(seed)
        words = [t[1] for t in tasks]
        cross = ref.Trace('bank',words)
        cross.student = general.Adaptive() if hard else ref.Student()
        base.rollout(seed,'solo',saved=logs['solo'],observer=cross.observe)
        other.append(general.assess('bank',cross,tasks,panel,lang) if hard
                     else ref.grade(cross,tasks,panel,lang))
        trace = ref.Trace('bank',words)
        base.rollout(seed,'bank',saved=logs['bank'],observer=trace.observe)
        scale = general.SCALE if hard else np.ones(3)
        for j,(target,phrase,_,priv) in enumerate(tasks):
            t = base.env.AXES.index(target)
            q = base.env.AXES.index(tuple(lang[word] for word in phrase))
            truth = y[t] @ priv
            gt = np.where(truth[:,ref.R]==truth[:,ref.L],tie,truth[:,ref.R]>truth[:,ref.L])
            scores = []
            for view in (x[q],y[q]):
                w = np.stack([trace.paths[j][-1],priv/scale])
                counts = ref.counts(view*scale,w,gt,np.zeros_like(tie) if hard else tie)
                scores.extend(counts.sum(1)/(360*ref.judge.N))
            np.testing.assert_allclose(scores[0],data['bank']['hits'][i,j,-1].sum()/43200)
            oracle.append(scores)
    data['cross'] = {k:np.stack([row[k] for row in other]) for k in fields}
    np.testing.assert_array_equal(data['cross']['paid'],data['solo']['paid'])
    results = paired(data)
    for stage,row in results.items():
        for metric,values in row.items():
            np.testing.assert_allclose(values['total'],summary['difference']['solo'][stage][metric],
                                       atol=1.e-12)
    return dict(paired=results,diagnosis=dict(zip(('as_is','private','field','both'),
                                                np.mean(oracle,0).tolist(),strict=True)),
                arrays=ref.digest(source))


if __name__=='__main__':
    result = dict(A=study(False),C=study(True),source=ref.digest(Path(__file__)))
    if OUT.exists():
        assert result==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(result,f,indent=1,allow_nan=False)
    for name in ('A','C'):
        print(name,result[name]['diagnosis'],result[name]['paired']['late'])
