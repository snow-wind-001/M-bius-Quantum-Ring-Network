"""E42E. Decompose observed policy differences without synthesizing any paid reply."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from analysis import crossing42_stream as stream
from analysis.estuary38_stats import SEED, _interval, summarize
from mqr.studies.crossing42_student import Student

run = stream.run
OUT = run.env.DATA/'crossing42_transfer.json'


def rebuild(log: dict, lessons: list, first_only: bool=False) -> stream.Trace:
    """Use only stored, paid menus after their execution, never a review or a free bit."""
    student = Student()
    trace = stream.Trace()
    for i,(_,(_,key,_)) in enumerate(lessons):
        student.begin(key)
        trace.observe('begin',student)
        for game in log['games']:
            if game['idx']!=i or game['review']:
                continue
            for event in game['events']:
                if event['buy'] and not (first_only and student.cards):
                    x = np.asarray(event['x'])
                    a,b = event['ij']
                    student.update(x[b]-x[a],event['bit'])
                    trace.observe('paid',student)
        assert len(student.cards)==(1 if first_only else log['lessons'][i]['paid'])
        student.seal()
        trace.observe('end',student)
    return trace


def components(bank, same, cross, solo) -> dict:
    """First pair = bank trajectory, second pair = reset trajectory. Expect aligned arrays."""
    use = .5*((bank-same)+(cross-solo))
    evidence = .5*((bank-cross)+(same-solo))
    np.testing.assert_allclose(use+evidence,bank-solo,rtol=0.,atol=1.e-12)
    return dict(use=use,trajectory=evidence,total=bank-solo,on_bank=bank-same,
                on_solo=cross-solo)


def estimates(arms: dict, tasks: list) -> dict:
    """Paired uncertainty, with thresholds recomputed after pooling the sampled openings."""
    t = np.array([[q[0] for q,_ in row] for row in tasks])
    late = np.indices(t.shape)[1]>=6
    groups = dict(all=t>=0,early=np.indices(t.shape)[1]<3,late=late,
                  change=t>0,level=t==0,late_change=late&(t>0))
    rng = np.random.default_rng(SEED)
    def sample(n):
        return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1./n),2500)])
    people,boards = sample(len(tasks)),sample(120)
    samples = {}
    for start in range(0,len(people),64):
        weights = people[start:start+64]
        opened = boards[start:start+64]
        channels = {}
        for key in ('bank','same','cross','solo'):
            values = arms[key]['hits'].astype(float)
            correct = (opened@values.reshape(-1,120).T).reshape(len(opened),*values.shape[:-1])
            stable = ((correct<34560)*np.arange(1,18)).max(-1)
            channels[key] = dict(first=correct[:,:,:,1]/43200.,end=correct[:,:,:,-1]/43200.,
                                 stable=stable.astype(float),extra=(correct[:,:,:,-1]-correct[:,:,:,1])/43200.)
        for metric in ('first','end','stable','extra'):
            summary = {k:c[metric] for k,c in channels.items()}
            summary.update(components(**summary))
            for group,mask in groups.items():
                w = weights[:,:,None]*mask
                denom = w.sum((1,2))
                for name,value in summary.items():
                    averages = (value*w).sum((1,2))/np.where(denom>0,denom,np.nan)
                    samples.setdefault((group,metric,name),[]).append(averages)
    return {g:{m:{k:_interval(np.concatenate(parts))
                  for (a,b,k),parts in samples.items() if a==g and b==m}
               for m in ('first','end','extra','stable')} for g in groups}


def sweep(arms: dict) -> dict:
    """No bootstrap or re-tuning in the diagnostic threshold plot."""
    out = {}
    for name,row in arms.items():
        hits = row['hits'].sum(3)
        out[name] = {}
        for threshold in range(75,86):
            stable = ((hits<threshold*432)*np.arange(1,18)).max(-1)
            out[name][str(threshold)] = dict(passed=int((stable<17).sum()),
                late=int((stable[:,6:]<17).sum()),stable=float(stable.mean()),
                late_stable=float(stable[:,6:].mean()))
    return out


def main() -> None:
    keys = run.sources()
    words = run.env.lang.load()
    tasks = [run.tasks(s) for s in run.SEEDS]
    cases = stream.exam()
    names = ('bank','solo','same','five')
    with np.load(stream.OUT.with_suffix('.npz'),allow_pickle=False) as saved:
        data = {name:{key:saved[f'{name}_{key}'] for key in ('paid','hits','old')} for name in names}
    side = {k:[] for k in ('cross','once','blank','correct')}
    for idx,(seed,lessons) in enumerate(zip(run.SEEDS,tasks,strict=True)):
        logs = run.base.run.load(seed,keys,run.DIR)
        reference = rebuild(logs['bank'],lessons)
        result = stream.grade(reference,lessons,cases,'bank',words)
        for k,values in result.items():
            np.testing.assert_array_equal(data['bank'][k][idx],values)
        actual = {cue:q[1-axis] for q,(axis,_,cue) in lessons}
        for name,trace,language in (
            ('cross',rebuild(logs['solo'],lessons),words),
            ('once',rebuild(logs['bank'],lessons,True),words),
            ('blank',reference,dict.fromkeys(words,0)),('correct',reference,actual)):
            side[name].append(stream.grade(trace,lessons,cases,name,language))
        print(seed,flush=True)
    for name,rows in side.items():
        data[name] = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_array_equal(data['bank']['paid'],data['same']['paid'])
    np.testing.assert_array_equal(data['cross']['paid'],data['solo']['paid'])
    assert np.all(data['once']['paid']==1)
    stats = summarize(data)
    stats['sweep'] = sweep(data)
    stats['effects'] = estimates(data,tasks)
    for m in ('stable','end'):
        for stage in ('all','late'):
            np.testing.assert_allclose(stats['effects'][stage][m]['total'],
                                       stats['difference']['solo'][stage][m],atol=1.e-12)
    stats['diagnostic'] = stream.breakdown(data,tasks,words)
    stats['sources'] = {str(p):run.fit.old.digest(p) for p in (
        stream.OUT,stream.OUT.with_suffix('.npz'),Path(__file__),
        Path('analysis/crossing42_transfer_plan.md'),Path(stream.__file__))}
    stream.old.inlet40_score.save(OUT,stats,data)
    print(stats['effects']['all']['stable'])


if __name__=='__main__':
    main()
