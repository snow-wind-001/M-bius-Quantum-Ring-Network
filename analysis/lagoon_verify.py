"""Independent ledger checks, full counterfactual audit and external-response replay."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import random
from time import perf_counter_ns

import numpy as np

from analysis.sail_summary import paired
from experiments.estuary_scale import replay
from experiments.fjord_scale import cube
from experiments.lagoon_study import (OUT,ROOT,courses,evaluate_arm,game,inputs,
                                     menus,prefix)
from mqr.studies.lagoon_agent import BANDS,Student,outputs
from mqr.studies.shore_go import State


def check_plan(d: dict) -> None:
    for name,expected in d['inputs'].items():
        f = (OUT if name.endswith('json') else ROOT/'analysis')/name
        assert sha256(f.read_bytes()).hexdigest()==expected


def read(name: str) -> dict:
    return json.loads((OUT/f'lagoon_{name}.json').read_text())


def interventions() -> dict:
    """One full eight-way legal intervention for each possible triple."""
    s = State(32)
    rng = random.Random(248990)
    tasks = {}
    for seed in range(24501,24533):
        for t in sum(courses(seed),[]):
            tasks[t.lags] = t
    from dataclasses import replace
    digest = sha256()
    for index in np.ndindex(8,8,8):
        q = tuple(int(i)+offset for i,offset in zip(index,BANDS))
        task = tasks.get(q) or replace(next(iter(tasks.values())),lags=q)
        histories,pair = cube(task,rng)
        mark = None
        ok = np.ones((8,8,8),bool)
        for k,h in enumerate(histories):
            b = replay(h)
            check = b.position_key(),b.legal_moves()
            mark = mark or check
            assert check==mark and all(p in check[1] for p in pair)
            if k>=4:
                assert h[-16:]==histories[k-4][-16:]
            s.start()
            for p in h:
                s.observe(p)
            target = task.answer(h,pair)
            assert target==((k>>((k>>2)&1))&1)
            ok &= outputs(s.votes(pair))==target
            digest.update(bytes(h+list(pair)+[target]))
        assert ok.sum()==1 and ok[index]
    return dict(triples=512,histories=4096,all_tested=512**2,digest=digest.hexdigest())


def clean(data: dict) -> dict:
    return {k:({i:v for i,v in sub.items() if i!='seconds'} if k=='summary' else sub)
            for k,sub in data.items()}


def gtp_audit(d: dict) -> int:
    ops = 0
    for seed,row in d['rows'].items():
        t,novel = courses(int(seed))
        for m,stored in row.items():
            again = evaluate_arm(int(seed),m,t[:24],novel,True,replay=stored)
            assert clean(again)==clean(stored)
            ops += again['cost']['action']
    return ops


def summarize(d: dict) -> dict:
    check_plan(d)
    out = {}
    for arm in d['means']:
        sums = Counter()
        per_word = []
        margins = []
        for trial in d['rows'].values():
            data = trial[arm]
            total = data['summary']['total']
            assert total==data['cost']['paid']==sum(r['paid'] for r in data['ledger'])
            for r in data['ledger']:
                margins.extend(r['margin'])
                curve = r['curve']
                assert len(curve)==r['paid']+1
                first = curve.find('1') if '1' in curve else 49
                stay = curve.rfind('0')+1 if curve.endswith('1') and r['final'] else 49
                assert r['n80']==first and r['sustained']==stay
                for k in ('accepted','final','old','incorrect','loss','miss','paid','first'):
                    sums[k] += r[k]
                sums['total'] += 1
                sums['lost_protected'] += r['accepted']*r['loss']
                for budget in (0,4,8,12,16,24,32,48):
                    sums[f'by{budget}'] += int(first<=budget)
            per_word.append(data['blind'][-1]['trial_hits'])
        sums['blind_hits'] = int(np.all(per_word,axis=2).sum())
        sums['blind_count'] = len(per_word)*16
        sums['games'] = len(margins)
        sums['wins'] = sum(m>0 for m in margins)
        sums['margin_mean'] = np.mean(margins)
        out[arm] = dict(sums)
    curves,eligible,fee,match = [],[],[],[]
    for row in d['rows'].values():
        a,b = (row[k] for k in ('semantic','cold'))
        if 'queue' in row:
            assert a['ledger']==row['queue']['ledger'] and a['blind']==row['queue']['blind']
        for x,y in zip(a['ledger'],b['ledger'],strict=True):
            assert x['target']==y['target']
            if x['n80']<49 and 0<y['n80']<49:
                eligible.append(1.-x['n80']/y['n80'])
        x,y = a['summary'],b['summary']
        delta = y['total']-x['total']
        fee.append(delta)
        match.append(int(delta>0 and x['all_online']>=y['all_online'] and x['all_final']>=y['all_final']))
        curves.append((y['last_paid']-x['last_paid'])-(y['early_paid']-x['early_paid']))
    z = d['minus_semantic']['cold']
    ok = (z['total'][1]>0 and paired(curves)[1]>0 and z['all_online'][2]<=.01
          and z['all_final'][2]<=.01 and d['means']['semantic']['max_drop']<=.01)
    out['checks'] = dict(speed=paired(curves),saved=sum(x>0 for x in fee),both=sum(match),
                         eligible=len(eligible),gain=np.mean(eligible),main=bool(ok),
                         vs_surface=bool(d['minus_semantic']['lexical']['transfer'][2]<0)
                         if 'lexical' in d['means'] else None)
    if 'late' in d['means']:
        difference = []
        for trial in d['rows'].values():
            a,b = trial['semantic']['ledger'],trial['late']['ledger']
            difference.append([sum(e['paid'] for e in a[:8]),
                               sum(y['paid']-x['paid'] for x,y in zip(a[8:],b,strict=True))])
        out['checks'].update(early_cost=paired(np.array(difference)[:,0]),
                             late_savings=paired(np.array(difference)[:,1]))
    return out


def timings(arm: str) -> dict:
    s = Student(arm)
    tasks,_ = courses(24888)
    X = inputs(24888,arm,tasks)
    lookup,act,teach,exam = [],[],[],[]
    for i,t in enumerate(tasks):
        before = perf_counter_ns()
        s.begin(X[i])
        lookup.append(perf_counter_ns()-before)
        for j in range(3):
            rng = random.Random(40000+3*i+j)
            noise = random.Random(60000+3*i+j)
            b = prefix(rng)
            s.open_game()
            for z in b.move_history:
                s.push(z)
            for _ in range(16):
                p = menus(b,rng)
                begin = perf_counter_ns()
                offer = s.act(p)
                act.append(perf_counter_ns()-begin)
                b.play(p[0][offer.action])
                from experiments.keel_play import menu
                b.play(menu(b,rng,1)[0])
                for z in b.move_history[-2:]:
                    s.push(z)
                bad = noise.random()<.06
                verdict = (bool((t.answer(b.move_history[:-2],p[offer.ask])==offer.prediction)^bad)
                           if offer.ask is not None else None)
                start = perf_counter_ns()
                s.receipt(verdict)
                if verdict is not None:
                    teach.append(perf_counter_ns()-start)
            b.play(100)
            b.play(100)
        s.finish()
        start = perf_counter_ns()
        s.stored(X[i:i+1])
        exam.append(perf_counter_ns()-start)
    def us(z):
        return [len(z),*list(np.quantile(z,[.5,.95])/1000)]
    return dict(start=us(lookup),step=us(act),paid=us(teach),stored=us(exam),persistent=s.size())


def main() -> None:
    d = read('study')
    r = read('gtp')
    g = read('guard')
    data = dict(primary=summarize(d),external=summarize(r),replay=gtp_audit(r),
                interventions=interventions(),**{k:summarize(v) for k,v in g.items()})
    data['latency'] = {m:timings(m) for m in ('semantic','queue','nearest','ridge')}
    (OUT/'lagoon_verify.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    print(data['replay'],data['primary']['checks'],data['ordinary']['checks'])


if __name__=='__main__':
    main()
