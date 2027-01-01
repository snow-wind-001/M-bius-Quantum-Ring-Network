"""E37B independent students and opening clusters. No access from the decision code."""
from __future__ import annotations

import json
import numpy as np

from analysis import berth_score as ref
from analysis.berth_stats import _interval, _resample
from experiments import berth_clarify as exp

env = exp.env
OUT = env.DATA / 'berth_clarify.json'
DRAWS = 2500


def exam(seed: int, arm: dict, inputs: tuple, scores: dict) -> tuple:
    x,y,tie,positions = inputs
    start,finish,old,den,paid,weak,familiar,correct,wrong = [],[],[],[],[],[],[],[],[]
    rows = arm['rows']
    w = np.array([r['weights'][-1] for r in rows])
    for i, (target,(time,space)) in enumerate(exp.courses(seed)):
        row = rows[i]
        label = 3*target[0]+target[1]
        time = int(np.argmax(scores[time]))
        a,b = 3*time+row['initial'],3*time+row['chosen']
        initial = np.array([row['weights'][0]])
        np.testing.assert_allclose(initial[0],w[i-1] if i else np.eye(1,x.shape[-1])[0],
                                   rtol=0,atol=0)
        start.append(ref.compare(x[a],initial,y[label],tie)[0])
        snapshots = np.zeros((9,env.N),int)
        snapshots[i:] = ref.compare(x[b],(w[i:]+w[i])*.5,y[label],tie)
        finish.append(snapshots[i])
        snapshots[:i] = snapshots[i]
        old.append(snapshots)
        den.append((y[label]!=0).reshape(env.N,-1).sum(1))
        paid.append(len(row['weights'])-1)
        weak.append(row['gap']<1)
        familiar.append(space in env.lang.load())
        correct.append(a!=label and b==label)
        wrong.append(a==label and b!=label)
    ledger = ref.ledger(arm['games'],positions)
    require = env.require
    require(arm['paid']==sum(paid)==len(ledger['train']) and ledger['overlap']==0,'cost or leak')
    require(len(arm['games'])==30 and all(g['history'][-2:]==[100,100] for g in arm['games']),'end')
    extra = [r['extra_ns'] for r in rows if r['fit']]
    audit = dict(review=ledger['review'],paid=sum(paid),n=ledger['n'],
                 peak=max(arm['peak'],max(r['stage_bytes'] for r in rows)),
                 forced=sum(r['forced'] for r in rows),refits=sum(len(r['extra_steps']) for r in rows),
                 extra=extra,success=sum(correct),harm=sum(wrong))
    columns = [start,finish,old,den,paid,weak,familiar,correct,wrong]
    return tuple(map(np.asarray,columns)),audit


def compute(data: dict) -> dict:
    rng = np.random.default_rng(372013)
    n,b = len(exp.SEEDS),env.N
    users = np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),DRAWS)])
    openings = np.vstack([np.ones(b),rng.multinomial(b,np.full(b,1/b),DRAWS)])
    z = data['keep']
    weak,known = z[5],z[6]
    masks = dict(all=np.ones_like(weak),weak=weak,new=~known,replica=known,
                 weak_new=weak & ~known,weak_replica=weak & known)
    out = dict(estimate={},difference={},observed={},draws=DRAWS,seed=372013)
    raw = {}
    for mode,r in data.items():
        start,end,old,den,paid,weak,known,correct,harm = r
        assert all(np.array_equal(r[j],z[j]) for j in (3,5,6))
        results,observed = {},{}
        for index in range(0,DRAWS+1,64):
            part = slice(index,index+64)
            counts = _resample(den,openings[part])
            marks = _resample(end,openings[part])
            rates = marks/counts
            start_rate = _resample(start,openings[part])/counts
            ongoing = _resample(old,openings[part])
            np.testing.assert_array_equal(ongoing.diagonal(axis1=2,axis2=3),marks)
            worst = (marks-ongoing.min(axis=3))/counts
            for name,mask in masks.items():
                if not mask.any():
                    continue
                v = users[part,:,None]*mask
                total = v.sum((1,2))
                def mean(a):
                    return (v*a).sum((1,2))/total
                fields = dict(end=mean(rates),gain=mean(rates-start_rate),paid=mean(paid),
                              held=mean(5*marks>=4*counts))
                if name=='all':
                    fields['worst'] = (users[part]*worst[:,:,:8].mean(2)).sum(1)/n
                for key,a in fields.items():
                    results.setdefault(name,{}).setdefault(key,np.empty(DRAWS+1))[part] = a
                if not index:
                    observed[name] = dict(n=int(mask.sum()),corrected=int(correct[mask].sum()),
                        harmed=int(harm[mask].sum()),failed=int((5*marks[0,mask]<4*counts[0,mask]).sum()),
                        zero=int((paid[mask]==0).sum()),paid=int(paid[mask].sum()))
        out['observed'][mode] = observed
        out['estimate'][mode] = {n:{k:_interval(a) for k,a in f.items()} for n,f in results.items()}
        raw[mode] = results
    for control in ('ask','keep'):
        out['difference'][control] = {
            name:{k:_interval(a-raw[control][name][k]) for k,a in f.items()}
            for name,f in raw['repair'].items()}
    d = out['difference']
    full = d['keep']['all']
    out['gates'] = dict(weak='weak' in d['ask'] and d['ask']['weak']['end'][1]>0.,
                        overall=full['end'][1]>0.,cost=full['paid'][2]<=1.,
                        worst=full['worst'][2]<.005)
    return out


def main() -> None:
    lock = exp.inputs()
    scores = exp.lang.scores()
    raw = json.loads(exp.EXAM.read_bytes())
    assert raw['inputs']==lock
    inputs = ref.exam_data(raw['records'])
    old = {env.restore(row['history']).position_key() for row in env.load()}
    assert len(inputs[-1])==450 and not inputs[-1].intersection(old)
    logs = {s:exp.load(s,lock) for s in exp.SEEDS}
    overlap = 0
    for game_dir,positions in [(ref.run.DIRECTORY,inputs[-1]),(exp.DIR,old)]:
        for path in game_dir.glob('*.json'):
            for log in json.loads(path.read_bytes())['arms'].values():
                for g in log['games']:
                    b = env.GoBoard(10)
                    for j,p in enumerate(g['history'][:49]):
                        if j in env.TIMES:
                            overlap += int(b.position_key() in positions)
                        b.play(p)
    assert overlap==0
    arrays,ledger = {},{}
    for mode in exp.ARMS:
        rows = [exam(s,log[mode],inputs,scores) for s,log in logs.items()]
        arrays[mode] = tuple(np.stack(c) for c in zip(*(a for a,_ in rows),strict=True))
        meta = [v for _,v in rows]
        ledger[mode] = {k:np.sum([v[k] for v in meta],axis=0).tolist()
                        for k in ('paid','forced','refits','n','review','success','harm')}
        ledger[mode]['peak'] = max(v['peak'] for v in meta)
        times = [t for v in meta for t in v['extra']]
        ledger[mode]['extra_ns'] = [len(times),sum(times),float(np.median(times)) if times else 0.]
    result = compute(arrays)
    result.update(ledger=ledger,exam=ref.digest(exp.EXAM),cross_overlap=overlap,
                  logs={str(s):ref.digest(exp.DIR/f'{s}.json') for s in logs})
    if OUT.exists():
        assert json.loads(OUT.read_bytes())==result
    else:
        with OUT.open('x') as f:
            json.dump(result,f,indent=2,allow_nan=False)
    print(ledger,result['gates'])


if __name__=='__main__':
    main()
