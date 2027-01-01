"""Blind evaluation and paired old-skill loss during unannounced regime changes."""
from __future__ import annotations

from collections import Counter
import json

import numpy as np

from analysis.estuary38_stats import _interval
from analysis.sound39_score import build_exam, counts6, env, L, R, ref, require, verify_game
from experiments import sound39_life as life, sound39_life_panel as panel, sound39_panel

OUT = env.DATA/'sound39_life_score.json'
NPZ = OUT.with_suffix('.npz')
PHASES = dict(change=[0,1,2],independent=[3],noise=[4],returning=[5,6,7],all=list(range(8)))


def examine(arm: dict, tasks: list, lang: dict, exam: tuple) -> dict:
    """Fourteen lessons, first six retained. No grade or target at the noise step."""
    x,y,tie,_ = exam
    rows = arm['rows']
    hits = np.zeros((8,17,120),np.uint16)
    old = np.zeros((6,9,120),np.uint16)
    candidates = np.full((8,3),-1.,float)
    for i,(target,words,_,coeff) in enumerate(tasks):
        if i==6+life.NOISE:
            continue
        query = tuple(lang[word] for word in words)
        view = x[env.AXES.index(query)]
        truth = y[env.AXES.index(target)] @ coeff
        gt = np.where(truth[:,R]==truth[:,L],tie,truth[:,R]>truth[:,L])
        if i<6:
            w = np.array([arm['initial'][i]]+[r['archive'][i] for r in rows])
            old[i] = counts6(view,w,gt)
        else:
            j = i-6
            row = rows[j]
            w = np.array(row['path'])
            require(1<len(w)<=17 and np.array_equal(w[-1],row['archive'][i]),'deployed head')
            h = counts6(view,w,gt)
            hits[j,:len(w)] = h
            hits[j,len(w):] = h[-1]
            d = row['decision']
            alt = counts6(view,np.array(d['alternatives']),gt).sum(1)/43200
            candidates[j,:len(alt)] = alt
            candidates[j,2] = h[-1].sum()/43200
            chosen = d['index'] if d['index']>=0 else d['active']
            require(abs(alt[chosen]-candidates[j,2])<1.e-9,'selection mismatch')
    cost = np.array([len(r['path'])-1 for r in rows])
    monitor = np.array([r['decision']['fees'] for r in rows])
    return dict(cost=cost,monitor=monitor,hits=hits,old=old,choice=candidates)


def inference(groups: dict, draws: int=2500) -> dict:
    """Aggregate 18 paired students, 120 shared openings. Never treat noise as a skill."""
    n,boards = groups['grow']['hits'].shape[0],120
    rng = np.random.default_rng(392147)
    person = np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,draws)])/n
    keys = np.vstack([np.ones(boards),rng.multinomial(boards,np.ones(boards)/boards,draws)])
    result = dict(estimate={},observed={},difference={},draws=draws,seed=392147)
    curves = {}
    for name,group in groups.items():
        by_phase = {g:{} for g in PHASES}
        observed = {}
        for start in range(0,draws+1,48):
            seg = slice(start,start+48)
            def pool(x):
                return (keys[seg] @ x.reshape(-1,boards).T).reshape(-1,*x.shape[:-1])
            old = pool(group['old'])
            count = pool(group['hits'])
            passed = 5*count>=4*43200
            stable = np.where(passed,0,np.arange(1,18)).max(-1)
            first = np.where(passed.any(-1),passed.argmax(-1),17)
            end = count[:,:,:,-1]/43200
            for k,idx in PHASES.items():
                skill = [j for j in idx if j!=life.NOISE]
                upto = max(idx)+2
                drop = (old[:,:,:,0]-old[:,:,:,:upto].min(-1))/43200
                amount = group['cost'][:,idx].sum(1)
                extra = group['monitor'][:,idx].sum(1)
                channels = dict(old=drop.mean(2),paid=amount,monitor=extra,total=amount+extra)
                if skill:
                    channels.update(end=end[:,:,skill].mean(-1),held=(stable[:,:,skill]<17).mean(-1),
                                    stable=stable[:,:,skill].mean(-1),n80=first[:,:,skill].mean(-1))
                for metric,value in channels.items():
                    by_phase[k].setdefault(metric,np.empty(draws+1))[seg] = (person[seg]*value).sum(1)
                if start==0:
                    observed[k] = dict(paid=int(amount.sum()),monitor=int(extra.sum()),
                                       count=n*len(skill),held=int((stable[0][:,skill]<17).sum()))
        curves[name] = by_phase
        result['observed'][name] = observed
        result['estimate'][name] = {k:{m:_interval(a) for m,a in items.items()}
                                   for k,items in by_phase.items()}
    for name,control in curves.items():
        if name!='grow':
            result['difference'][name] = {k:{m:_interval(a-control[k][m]) for m,a in row.items()}
                                          for k,row in curves['grow'].items()}
    d = result['difference']
    result['gates'] = dict(shift=d['plain']['change']['end'][1]>0.,
                           return_speed=d['solo']['returning']['stable'][2]<0.,
                           expense=d['solo']['all']['total'][2]<0.,
                           old=d['plain']['all']['old'][2]<.005)
    return result


def ledger(data: list, arm: str, arrays: dict) -> dict:
    games = [g for student in data for g in student['arms'][arm]['games']]
    review = [e['act']==e['bit'] for g in games if g['review'] for e in g['events']]
    paid = [e for g in games for e in g['events'] if e['buy']]
    require(len(paid)==arrays['cost'].sum() and len(games)==18*len(data),'fee mismatch')
    stats = {}
    for k,idx in PHASES.items():
        actions = [s['arms'][arm]['rows'][j]['decision'] for s in data for j in idx]
        scores = arrays['choice'][:,idx].reshape(-1,3)
        valid = scores[:,1]>=0
        regret = scores[valid,:2].max(-1)-scores[valid,2]
        stats[k] = dict(counts=dict(Counter(d['choice'] for d in actions)),pairs=int(valid.sum()),
                        lost=int((regret>1.e-10).sum()),mean=float(regret.mean()) if valid.any() else None)
    return dict(games=len(games),paid=len(paid),review=[sum(review),len(review)],
                selections=stats,peak=max(s['arms'][arm]['peak'] for s in data),
                end=max(s['arms'][arm]['end'] for s in data),
                fits=sum(r['decision']['fits'] for s in data for r in s['arms'][arm]['rows']),
                total=int(len(paid)+len(review)+arrays['monitor'].sum()),
                median_update_ns=float(np.median([e['ns'][2] for e in paid])),
                median_commit_ns=float(np.median([r['ns'] for s in data for r in s['arms'][arm]['rows']])))


def main() -> None:
    exam = build_exam(panel.load())
    for previous in (ref.make_exam(),ref.make_exam(life.run.scene.load()),ref.make_exam(sound39_panel.load())):
        require(not previous[-1].intersection(exam[-1]),'old overlap')
    keys = life.inputs()
    data,files,groups = [],{},{k:[] for k in life.POLICIES}
    warm_cost,warm_review,language = [],0,0
    for seed in life.run.SEEDS:
        path = life.DIR/f'{seed}.json'
        d = json.loads(path.read_bytes())
        require(d['inputs']==keys and d['seed']==seed,'mismatch')
        files[str(seed)] = ref.digest(path)
        tasks,lang,_ = life.schedule(seed)
        prefix = json.loads((life.run.DIR/f'{seed}.json').read_bytes())['arms']['field']
        warm_cost.append(sum(r['paid'] for r in prefix['lessons'][:6]))
        warm_review += 16
        for j,t in enumerate(tasks[6:]):
            language += int(tuple(lang[w] for w in t[1])==t[0])
            for row in d['monitor'][j]:
                b = env.restore(row['history'])
                require(b.position_key() not in exam[-1],'monitor exam overlap')
                require(all(b.is_legal(p) for p in row['points']),'illegal monitor')
        data.append(d)
        for arm in life.POLICIES:
            record = d['arms'][arm]
            for g in record['games']:
                verify_game(g,exam)
            groups[arm].append(examine(record,tasks,lang,exam))
        for a,b in zip(d['arms']['grow']['games'],d['arms']['two']['games'],strict=True):
            require(a['history']==b['history'],'two-bank history')
            for x,y in zip(a['events'],b['events'],strict=True):
                require(all(x[k]==y[k] for k in ('points','ij','act','buy','bit')),'two-bank decisions')
    arrays = {m:{k:np.stack([r[k] for r in rows]) for k in rows[0]} for m,rows in groups.items()}
    for k,a in arrays['grow'].items():
        np.testing.assert_array_equal(a,arrays['two'][k])
    res = inference(arrays)
    res.update(files=files,exam=ref.digest(panel.BANK),warm_paid=sum(warm_cost),warm_review=warm_review,
               language=[language,len(data)*8],exam_states=len(exam[-1]))
    res['ledger'] = {m:ledger(data,m,arrays[m]) for m in life.POLICIES}
    whole = {f'{m}_{k}':a for m,r in arrays.items() for k,a in r.items()}
    if NPZ.exists():
        with np.load(NPZ,allow_pickle=False) as z:
            for k,v in whole.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        with NPZ.open('xb') as f:
            np.savez_compressed(f,**whole)
    res['arrays'] = ref.digest(NPZ)
    if OUT.exists():
        require(json.loads(OUT.read_bytes())==res,'unreproduced')
    else:
        with OUT.open('x') as f:
            json.dump(res,f,indent=1,allow_nan=False)
    print(res['gates'])


if __name__=='__main__':
    main()
