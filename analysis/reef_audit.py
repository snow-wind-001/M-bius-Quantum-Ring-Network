"""Reconcile conditional speed, protected trajectories and active-teaching costs."""
from hashlib import sha256
import json

import numpy as np

from analysis.dune_all_check import paired
from analysis.dune_check import span
from analysis.reef_check import verify
from experiments import reef_study as a, reef_compact as b, reef_stream as c
from experiments import reef_guided as d, reef_patient as e
from mqr.studies.reef_agent import base_scores
from mqr.studies.reef_stream import Explicit, Moments


def compare_updates(raw: dict) -> dict:
    maxima = np.zeros(4)
    n = 0
    keys = c.cues()
    for seed,data in raw['rows'].items():
        tasks = c.schedule(int(seed))[0]
        main,ref = Moments(),Explicit()
        for r in data['stream']['ledger']:
            if not r['step']:
                continue
            cue = keys[tasks[r['i']].text]
            h = r['trace'][-1]//8
            assert h==r['code']//8
            main.prior = ref.prior = base_scores(cue.options)
            for model in (main,ref):
                model.commit(model.prepare(cue.vector,h))
            expected = np.eye(4)[ref.labels]
            predicted = ref.keys @ main.shared+ref.base
            private = (expected-predicted)/np.sqrt(main.rho)
            maxima = np.maximum(maxima,[abs(main.shared-ref.shared).max(),abs(private-ref.private).max(),
                abs(main.last-ref.last),abs(predicted+ref.private*np.sqrt(main.rho)-expected).max()])
            assert abs(main.last-r['step'])<1.e-10
            n += 1
    assert max(maxima)<1.e-10
    return dict(count=n,maxima=maxima.tolist())


def check(m, label: str, arm: str) -> dict:
    raw = json.loads(m.FILE.read_bytes())
    stats = json.loads((a.OUT/f'reef_{label}.json').read_bytes())
    assert stats['digest']==sha256(m.FILE.read_bytes()).hexdigest() and raw['inputs']==m.inputs()
    assert sum(len(r['ledger'])*2 for row in raw['rows'].values() for r in row.values())==stats['games']
    arm_stats = {}
    for k in m.ARMS:
        rec = []
        for data in raw['rows'].values():
            r = data[k]
            fresh = [x for x in r['ledger'] if x['i']>=10 and not x['repeat']]
            times = np.array([span(x['trace'],x['code'],np.array(raw['scores'])) for x in fresh])
            count = r['count']
            alt = count.get('alternative',0)
            assert 0<=alt<=count['paid']==sum(x['paid'] for x in r['ledger'])
            q = dict(total=count['paid'],alt=alt,eff=count['paid']+.2*alt,queries=count.get('pairs',0),
                     undecided=sum(x['left']>1 for x in fresh),lost=int(sum(times[:,1]==33)))
            q.update({f'by{j}':(times[:,0]<=j).mean() for j in (0,1,2,4,8,16,32)})
            rec.append(q)
        arm_stats[k] = rec
    charges = {}
    if m in (d,e):
        for k,v in arm_stats.items():
            if k==arm:
                continue
            diff = paired([{j:x[j]-y[j] for j in x} for x,y in zip(arm_stats[arm],v,strict=True)])
            tests = stats['diff'][k]
            delta = tests['delta']
            valid = (all(flag for gate,flag in tests['gates'].items() if gate!='price') and
                     min(delta[j][1] for j in ('exceptions_actions','exceptions_all_actions',
                                              'independent_actions'))>=-.03 and
                     delta['new_unique'][1]>=-.02)
            charges[k] = dict(diff=diff,raw=bool(valid and diff['total'][2]<0),
                              adjusted=bool(valid and diff['eff'][2]<0))
    out = dict(games=stats['games'],stats={k:paired(v) for k,v in arm_stats.items()},charges=charges)
    if m is c:
        out['projection'] = compare_updates(raw)
    return out


def main() -> None:
    verify(e,'patient_check',tuple(i for i,q in enumerate(e.UNSEEN) for _ in q),'wait')
    all_data = {key:check(m,key,arm) for m,key,arm in
                ((a,'check','metric'),(b,'compact_check','compact'),(c,'stream_check','stream'),
                 (d,'guided_check','guided'),(e,'patient_check','wait'))}
    print('games',sum(r['games'] for r in all_data.values()),all_data['stream_check']['projection'])
    (a.OUT/'reef_audit.json').write_text(json.dumps(all_data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
