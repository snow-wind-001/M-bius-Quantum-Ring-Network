"""Audit paired feedback, restart the policy from verdicts and aggregate by student."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from analysis.jetty_summary import ROOT, RESULTS, paired
from experiments.jetty_pair import STRINGS, PLAN, MODES
from mqr.studies.jetty_register import Registry


def replay(test: list, root: str, symmetric: bool) -> tuple:
    """Interleave all eight phrases and restart after every round of purchases."""
    args = (root,STRINGS[:10],symmetric)
    agent = Registry(*args)
    active = {}
    count = 0
    for t in range(8):
        for j,r in enumerate(test):
            query = STRINGS[10+2*j+t%2]
            if t>=len(r['receipts']):
                continue
            base,pick,verdict,evidence = r['receipts'][t]
            assert evidence==0 or evidence==(2*pick-1)*(2*verdict-1)
            assert agent.offer(query,base,evidence!=0)==(pick,True)
            agent.settle(bool(verdict))
            count += 1
            assert all(agent.prediction(q,0)==p for q,p in active.items())
            if agent.checks[min(STRINGS[10+2*j:12+2*j])].choice is not None:
                active[query] = agent.prediction(query,0)
        agent = Registry.resume(agent.pack(),*args)
        assert all(agent.offer(q,1,True)==(1,False) for q in STRINGS[:10])
    for j,r in enumerate(test):
        q = STRINGS[10+2*j]
        for x in (q,STRINGS[11+2*j]):
            assert agent.offer(x,1,True)==(1^int(r['choice']==1),False)
        c = agent.checks[min(STRINGS[10+2*j:12+2*j])]
        assert c.paid==r['paid'] and c.choice==r['choice']
    return count,len(agent.pack())


def measure(cases: list, name: str) -> dict:
    metrics = {k:np.array([a[k] for a in cases]) for k in ('zero','initial')}
    for k in ('paid','route','hit','choice'):
        metrics[k] = np.array([[row[k] for row in a[name]] for a in cases])
    choice = metrics.pop('choice')
    metrics['miss'] = (choice==None).astype(float)  # None is an unresolved decision.
    metrics['flip'] = (choice==1).astype(float)
    metrics['pass'] = (metrics['route']>=.80).astype(float)
    return metrics


def main() -> None:
    source = (RESULTS/'jetty_pair.json').read_bytes()
    pair = json.loads(source)
    main = json.loads((RESULTS/'jetty_online.json').read_bytes())
    assert pair['plan']==sha256(PLAN.read_bytes()).hexdigest()
    for a,b in zip(main['meta']['streams'],pair['meta']['streams'],strict=True):
        assert all(a[k]==b[k] for k in ('seed','source','prior'))
        assert a['pairs']==b['pairs'][:72]
        assert len(set(tuple(sorted(k)) for k in b['pairs']))==144
    output = dict(source=sha256(source).hexdigest(),panels={},online={},transfer={},diff={})
    receipts = restarts = largest = 0
    controls = {}
    for mode,run in pair['runs'].items():
        assert mode in MODES
        rows = run['rows']
        for a,b in zip(main['runs']['live']['rows'],rows,strict=True):
            assert b['target']==a['target'] and b['evidence']==a['evidence']
            for e,p,v in zip(b['evidence'],b['pick'],b['bit'],strict=True):
                assert e==0 or e==(2*p-1)*(2*v-1)
        output['online'][mode] = dict(
            hit=float(np.mean([r['hits'] for r in rows])/32),
            infer_ms=float(1000*np.mean([r['infer_s'] for r in rows])),
            update_ms=float(1000*np.mean([r['learn_s'] for r in rows])),
            step=float(np.mean([r['step'] for r in rows])))
        for path,exams in run['exams'].items():
            output['panels'][path] = {k:{key:float(np.mean(t[key])) for key in
                                      ('hit','route','flip','command','stable')} for k,t in exams.items()}
            controls[path] = np.array(exams['H64']['hit'])
        if not run['transfer']:
            continue
        stats = []
        for i,group in enumerate(run['transfer']):
            assert len(group)==8
            line = {}
            for name in ('review','balanced'):
                x = measure(group,name)
                line[name] = {k:float(v.mean()) for k,v in x.items()}
                for j in range(32):
                    n,size = replay([a[name][j] for a in group],
                                    f"{output['source']}/{mode}/{i}/{j}",name=='balanced')
                    receipts += n
                    restarts += 8
                    largest = max(size,largest)
            line['per_phrase_zero'] = x['zero'].mean(1).tolist()
            stats.append(line)
        output['transfer'][mode] = stats
        for name in ('review','balanced'):
            curves = [measure(group,name) for group in run['transfer']]
            for i in (0,1):
                output['diff'][f'{mode}_{name}_64_minus_{i*16}'] = {
                    k:paired((v-curves[i][k]).mean(0)) for k,v in curves[-1].items()}
    output['first'] = {k:float(v.mean()) for k,v in measure(pair['runs']['simple']['first'],'review').items()}
    output['live_comparison'] = {k:paired(controls['double']-v) for k,v in controls.items()}
    output['native'] = pair['meta']['native']
    output['peak'] = pair['peak']
    output['audit'] = dict(receipts=receipts,restarts=restarts,largest=largest)
    (RESULTS/'jetty_pair_summary.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(output['audit'],output['native'],output['peak'])
    for mode,r in output['panels'].items():
        print(mode,*(round(v,4) for v in r['H64'].values()))
    for mode,stages in output['transfer'].items():
        print(mode)
        for data in stages:
            print(*(round(data['review'][k],4) for k in ('zero','paid','route','hit','miss','pass')),
                  round(data['balanced']['paid'],4))
        print('phrases',stages[-1]['per_phrase_zero'])
    print('first',output['first'])


if __name__=='__main__':
    main()
