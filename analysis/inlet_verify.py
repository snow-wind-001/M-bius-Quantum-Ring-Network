"""E23 independent checks, paired outcomes and reconstruction of all real White games."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import random
import resource
import sys
from time import perf_counter_ns

import numpy as np

from analysis.sail_summary import paired
from experiments.inlet_study import OUT, ROOT, choice, prefix, school
from mqr.studies.inlet_agent import Student


def read(key: str) -> dict:
    data = json.loads((OUT/f'inlet_{key}.json').read_text())
    for name,expected in data['inputs'].items():
        path = (OUT if name.endswith('json') else ROOT/'analysis')/name
        assert sha256(path.read_bytes()).hexdigest()==expected
    return data


def replay(records: dict) -> int:
    total = 0
    for seed,row in records.items():
        tasks = school(int(seed),True)
        for arm,d in row['arms'].items():
            s = Student(arm)
            for i,entry in enumerate(d['ledger']+d['returning']):
                idx = i if i<len(tasks) else i-len(tasks)
                t = tasks[idx]
                assert t.name==entry['name']
                n = int(seed)*100+idx+(0 if i<len(tasks) else 70)
                good,paid = 0,0
                for j,game in enumerate(entry['games']):
                    rng = random.Random(n*10+j)
                    noise = random.Random(n*10+j+10**11)
                    s.enter(t.name,t.text)
                    b = prefix(rng)
                    assert b.move_history==game['prefix']
                    for p in b.move_history:
                        s.push(p)
                    for a,z,y,w,target,ok in game['steps']:
                        pair = choice(b,rng)
                        assert pair==(a,z)
                        assert t.label(b.move_history,pair)==target
                        assert s.act(pair)==(y,ok is not None)
                        for p in (pair[y],w):
                            b.play(p)
                            s.push(p)
                        good += y==target
                        correct = (y==target)^(noise.random()<.06)
                        if ok is not None:
                            paid += 1
                            assert correct==ok
                        s.receipt(ok)
                        total += 1
                    assert len(b.move_history)==72
                    b.play(100)
                    b.play(100)
                    assert b.game_over and b.score()['margin_black']==game['margin']
                assert entry['online']==good/(20*len(entry['games']))
                assert entry['paid']==paid
            assert dict(s.meter)==d['meter']
    return total


def accounting(d: dict) -> dict:
    results = {}
    for arm in d['means']:
        count = Counter()
        all_steps,fees,returns = [],[],[]
        points = []
        for v in d['rows'].values():
            a = v['arms'][arm]
            assert a['summary']['total']==sum(t['paid'] for t in a['ledger'])
            for t in a['ledger']+a['returning']:
                points.extend(t['margin'])
            for t in a['ledger']:
                if t['group']=='noise':
                    count['false_noise'] += t['approved']
                    continue
                curve = np.array(t['curve'])>=7
                assert len(curve)==t['paid']+1
                first = int(curve.argmax()) if curve.any() else 61
                sustained = int(len(curve)-np.cumprod(curve[::-1]).sum()) if curve[-1] else 61
                assert first==t['n80'] and sustained==t['sustained']
                assert (not curve[-1])==bool(t['fail'])
                count['never'] += t['never']
                count['failed'] += t['fail']
                count['false_accept'] += t['approved']*t['fail']
                count['no_certificate'] += 1-t['approved']
                count['forgot'] += int(t['worst']>0)
                count['trials'] += 1
                all_steps.append(first)
            for k in ('compact','refuse','reuse','triple','atom','wake','shrink','expand',
                      'compiled_actions','write','skip','freeze'):
                count[k] += a['meter'].get(k,0)
            fees.append(a['summary']['total'])
            returns.append(a['summary']['review'])
        results[arm] = dict(count,by={n:int(sum(x<=n for x in all_steps)) for n in (4,8,16,24,32,48,60)},
                            games=len(points),black_wins=sum(x>0 for x in points),
                            margin=np.mean(points),paid=int(sum(fees)),review=int(sum(returns)))
    students = [r['arms'] for r in d['rows'].values()]
    joint = [v['joint']['summary'] for v in students]
    cold = [v['cold']['summary'] for v in students]
    saved = [a['total']<b['total'] for a,b in zip(joint,cold)]
    both = sum(x and a['all_online']>=b['all_online'] and a['all_final']>=b['all_final']
               for x,a,b in zip(saved,joint,cold))
    all_pass = sum(x and a['all_fail']==0 for x,a in zip(saved,joint))
    rate = []
    for v in students:
        for a,b in zip(v['joint']['ledger'],v['cold']['ledger'],strict=True):
            assert a['name']==b['name']
            if 'n80' in a and a['n80']<=60 and 0<b['n80']<=60:
                rate.append(1.-a['n80']/b['n80'])
    diff = d['minus_joint']['cold']
    passing = bool(diff['total'][1]>0 and diff['all_online'][2]<=.01
                   and diff['all_final'][2]<=.01 and d['means']['joint']['peak_forget']<=.01)
    results['comparison'] = dict(saved=sum(saved),both=both,perfect=all_pass,gain=np.mean(rate),
                                 eligible=len(rate),gate=passing)
    for base,other in [('joint','fifo'),('joint','table'),('cold','fifo_cold'),('flat','fifo_flat')]:
        if other in d['means']:
            for v in students:
                for field in ('ledger','returning'):
                    def clean(arm):
                        return [{k:z for k,z in t.items() if k!='elapsed'} for t in v[arm][field]]
                    assert clean(base)==clean(other)
    if 'newcomer' in d['means']:
        fields = {}
        for v in students:
            full = v['joint']['ledger']
            late = v['newcomer']['ledger']
            assert [a['name'] for a in full[12:]]==[a['name'] for a in late]
            for name,idx in [('after',range(35)),('back',range(16,28)),('change',range(3))]:
                for k in ('paid','online','final','n80'):
                    delta = [late[i][k]-full[12+i][k] for i in idx if k in late[i]]
                    fields.setdefault(name+'_'+k,[]).append(sum(delta) if k=='paid' else np.mean(delta))
            fields.setdefault('early',[]).append(sum(r['paid'] for r in full[:12]))
        results['late'] = {k:paired(z) for k,z in fields.items()}
    return results


def reachable(x: object, seen: set | None = None) -> int:
    """Approximate reachable bytes in process, excluding code/type objects and array aliases."""
    seen = set() if seen is None else seen
    if id(x) in seen:
        return 0
    seen.add(id(x))
    n = sys.getsizeof(x)
    if isinstance(x,dict):
        return n+sum(reachable(k,seen)+reachable(v,seen) for k,v in x.items())
    if isinstance(x,(tuple,set,list)):
        return n+sum(reachable(v,seen) for v in x)
    if hasattr(x,'__dict__'):
        return n+reachable(vars(x),seen)
    return n


def bench(arm: str) -> dict:
    seed = 23901
    s = Student(arm,threshold=.995)
    actions,updates,init = [],[],[]
    maximum = peak_history = peak_trials = 0
    for i,t in enumerate(school(seed,False)):
        for j in range(3):
            n = 10*(seed*100+i)+j
            rng = random.Random(n)
            noise = random.Random(n+10**11)
            b = prefix(rng)
            start = perf_counter_ns()
            s.enter(t.name,t.text)
            for p in b.move_history:
                s.push(p)
            init.append(perf_counter_ns()-start)
            for k in range(20):
                pair = choice(b,rng)
                start = perf_counter_ns()
                y,buy = s.act(pair)
                actions.append(perf_counter_ns()-start)
                if k==0:
                    maximum = max(maximum,reachable(s))
                    peak_history = max(peak_history,sum(sys.getsizeof(v) for v in s.state.banks))
                    peak_trials = max(peak_trials,sum(v.mass.nbytes for v in s.learning.values()))
                truth = t.label(b.move_history,pair) if t.lags else noise.randrange(2)
                from experiments.keel_play import menu
                b.play(pair[y])
                b.play(menu(b,rng,1)[0])
                for z in b.move_history[-2:]:
                    s.push(z)
                good = bool((y==truth)^(noise.random()<.06))
                start = perf_counter_ns()
                s.receipt(good if buy else None)
                if buy:
                    updates.append(perf_counter_ns()-start)
            b.play(100)
            b.play(100)
    def report(values):
        return [len(values),*list(np.quantile(values,[.5,.95])/1000)]
    return dict(peak=maximum,peak_history=peak_history,peak_trials=peak_trials,
                entry_us=report(init),act_us=report(actions),paid_us=report(updates))


def main() -> None:
    data = {k:accounting(read(k)) for k in ('study','confirm','gtp','query')}
    test = read('query')
    diff = test['minus_joint']['dense']
    s = data['query']['joint']
    data['query']['main_gate'] = bool(diff['total'][1]>0 and diff['all_online'][2]<=.01
                                      and diff['all_final'][2]<=.01
                                      and test['means']['joint']['peak_forget']<=.01
                                      and s['no_certificate']<=.05*s['trials']
                                      and not s['false_noise'])
    data['reconstructed'] = replay(read('gtp')['rows'])
    data['local'] = {m:bench(m) for m in ('joint','fifo','table')}
    data['rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (OUT/'inlet_verify.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['reconstructed'],data['study']['comparison'],data['confirm']['comparison'])


if __name__=='__main__':
    main()
