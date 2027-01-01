"""E38B. Paired tests of a real registry switch, with independent scoring of routing mistakes."""
from __future__ import annotations

from collections import Counter
import json

import numpy as np

from analysis import estuary38_score as ref
from analysis.estuary38_stats import _interval
from experiments import estuary38_switch as b

L,R = ref.L,ref.R
OUT = b.env.DATA/'estuary38_switch.json'
GROUPS = dict(change=slice(3),returning=slice(3,6),all=slice(6))


def examine(tasks: list, stream: dict, exam: tuple, lang: dict) -> tuple:
    features,teacher,tie,_ = exam
    rows = stream['events']
    hits = np.zeros((6,17,b.judge.N),np.uint16)
    old = np.empty((6,7,b.judge.N),np.uint16)
    paid = np.asarray([row['paid'] for row in rows])
    diagnostics = []
    for i,(target,words,_,coeff) in enumerate(tasks):
        x = features[b.env.AXES.index(tuple(lang[w] for w in words))]
        raw = teacher[b.env.AXES.index(target)] @ coeff
        truth = np.where(raw[:,R]==raw[:,L],tie,raw[:,R]>raw[:,L])
        if i<6:
            weights = [stream['old'][i]]+[r['recall'][i] for r in rows]
            old[i] = ref.counts(x,np.asarray(weights),truth,tie)
            continue
        j = i-6
        row = rows[j]
        a = ref.counts(x,np.asarray(row['path']),truth,tie)
        assert len(a)==1+paid[j] and row['path'][-1]==row['recall'][i]
        hits[j,:len(a)] = a
        hits[j,len(a):] = a[-1]
        d = row['decision']
        if 'alternatives' in d:
            tests = ref.counts(x,np.array(d['alternatives']+[row['proposed']]),truth,tie)
            test = tests.mean(-1)/360
            chosen = a[-1].mean()/360
            diagnostics.append(dict(choice=d['choice'],source=d['active'],accepted=d['route'],
                                    before=float(test[2]),final=chosen,incumbent=float(test[d['active']]),
                                    regret=float(max(test[:2])-chosen),best=int(test[:2].argmax())))
    return paid,hits,old,diagnostics


def metrics(arms: dict, draws: int=2500) -> dict:
    rng = np.random.default_rng(382013)
    n,banks = len(b.judge.SEEDS),b.judge.N
    people = np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1./n),draws)))/n
    boards = np.vstack((np.ones(banks),rng.multinomial(banks,np.full(banks,1./banks),draws)))
    result = dict(seed=382013,draws=draws,observed={},estimate={},difference={})
    channels = {}
    for m,values in arms.items():
        cost,hits,old = [np.stack([v[k] for v in values]) for k in range(3)]
        raw = {g:{} for g in GROUPS}
        obs = {}
        for t in range(0,draws+1,64):
            seg = slice(t,t+64)
            def pool(x):
                return (boards[seg] @ x.reshape(-1,banks).T).reshape(-1,*x.shape[:-1])
            marks = pool(hits)
            prior = pool(old)
            passed = 5*marks>=4*360*banks
            end = marks[:,:,:,-1]/(360*banks)
            sustained = np.max((~passed)*np.arange(1,18),-1)
            for group,part in GROUPS.items():
                last = 3 if group=='change' else 6
                worst = (prior[:,:,:,0]-prior[:,:,:,:last+1].min(-1))/(360*banks)
                channels_here = dict(end=end[:,:,part].mean(2),held=(sustained[:,:,part]<17).mean(2),
                    old=worst.mean(2),stable=sustained[:,:,part].mean(2),cost=cost[:,part].mean(1),
                    total=cost[:,part].sum(1))
                for name,a in channels_here.items():
                    raw[group].setdefault(name,np.empty(draws+1))[seg]=(people[seg]*a).sum(1)
                if t==0:
                    obs[group] = dict(n=cost[:,part].size,paid=int(cost[:,part].sum()),
                                      held=int((sustained[0,:,part]<17).sum()))
        result['observed'][m] = obs
        result['estimate'][m] = {g:{k:_interval(a) for k,a in v.items()} for g,v in raw.items()}
        channels[m] = raw
    for m in ('bank','solo'):
        result['difference'][m] = {g:{k:_interval(a-channels[m][g][k]) for k,a in v.items()}
                                    for g,v in channels['council'].items()}
    u = result['difference']
    result['gates'] = dict(recover=u['bank']['change']['end'][1]>0.,
                           accelerate=u['solo']['returning']['stable'][2]<0.,
                           total=u['solo']['all']['total'][2]<0.,old=u['bank']['all']['old'][2]<.005)
    return result


def main() -> None:
    lang = b.env.lang.load()
    exam = ref.make_exam()
    keys = b.inputs()
    logs = {s:b.run.load(s,keys,b.DIR) for s in b.judge.SEEDS}
    arms = {}
    ledger = {}
    for m in b.ARMS:
        arms[m] = [examine(b.schedule(seed),r[m],exam,lang) for seed,r in logs.items()]
        games = [g for r in logs.values() for g in r[m]['games']]
        rows = [row for r in logs.values() for row in r[m]['events']]
        review,paid,times = [],[],[]
        overlap = 0
        for g in games:
            board = b.env.GoBoard(10)
            for j,p in enumerate(g['history']):
                if j>=8 and j<=48 and j%4==0:
                    overlap += int(board.position_key() in exam[3])
                board.play(p)
            assert board.game_over and board.move_history[-2:]==[100,100]
            for e in g['events']:
                assert (e['bit'] is not None)==(g['review'] or e['buy'])
                if e['bit'] is not None:
                    (review if g['review'] else paid).append(int(e['act']==e['bit']))
                if e['buy']:
                    times.append(e['ns'][2])
        assert len(paid)==sum(r['paid'] for r in rows)
        ledger[m] = dict(review=[sum(review),len(review)],paid=[sum(paid),len(paid)],overlap=overlap,
                         fits=sum(r['decision']['trained'] for r in rows),games=len(games),
                         peak=max(r[m]['peak'] for r in logs.values()),
                         final=max(r[m]['final'] for r in logs.values()),median_ns=float(np.median(times)))
    scores = metrics(arms)
    scores['ledger'] = ledger
    scores['files'] = {str(s):ref.digest(b.DIR/f'{s}.json') for s in logs}
    scores['routing'] = [v[3] for v in arms['council']]
    scores['decisions'] = {}
    for g,part in GROUPS.items():
        choices = [row for seq in scores['routing'] for row in seq[part]]
        scores['decisions'][g] = dict(counts=dict(Counter(v['choice'] for v in choices)),
            selected=sum(v['accepted']==v['best'] for v in choices),n=len(choices),
            mean_regret=float(np.mean([v['regret'] for v in choices])),
            gain_over_current=float(np.mean([v['final']-v['incumbent'] for v in choices])),
            gain_over_mix=float(np.mean([v['final']-v['before'] for v in choices])))
    if OUT.exists():
        assert json.loads(OUT.read_bytes())==scores
    else:
        with OUT.open('x') as f:
            json.dump(scores,f,allow_nan=False,indent=1)
    print(scores['ledger'], scores['gates'])


if __name__=='__main__':
    main()
