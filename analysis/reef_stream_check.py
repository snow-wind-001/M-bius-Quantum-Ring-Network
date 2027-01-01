"""Compare the same pupil and a cold restart at every lesson. Never award unasked labels."""
import json

import numpy as np

from analysis.dune_all_check import paired
from analysis.dune_check import span
from analysis.dune_consensus_check import speed
from analysis.reef_check import verify
from experiments import reef_stream as m


def main() -> None:
    name = 'stream_check'
    targets = tuple(i for i,q in enumerate(m.UNSEEN) for _ in q)
    result = verify(m,name,targets,'stream')
    data = json.loads(m.FILE.read_bytes())
    grid = np.array(data['scores'])
    logs = data['rows']
    costs = []
    max_step = 0.
    records = {a:[] for a in ('stream','fresh','late_stream','half')}
    for seed,row in logs.items():
        tasks = m.schedule(int(seed))[0]
        assert row['stream']['digest']==row['explicit']['digest']==row['queue']['digest']
        for a,b in zip(row['stream']['ledger'],row['explicit']['ledger'],strict=True):
            assert all(a[k]==b[k] for k in a if k!='step')
            max_step = max(max_step,abs(a['step']-b['step']))
        assert max_step<1.e-10
        for r,z in zip(row['stream']['snapshots'],row['explicit']['snapshots'],strict=True):
            assert r['probes']==z['probes'] and r['held']==z['held']
        for arm,rec in records.items():
            ledger = row[arm]['ledger']
            assert len(ledger)==(81 if arm.startswith('late') else 91)
            firsts,hits,fees = [],[],[]
            for l in ledger:
                t = tasks[l['i']]
                assert l['code']==t.code and len(l['trace'])==l['paid']+1<=33
                if arm=='fresh':
                    result['games'] += 2
                    l['repeat'] = t.repeat>=0
                if l['i']>=10 and t.repeat<0:
                    firsts.append(span(l['trace'],l['code'],grid))
                    fees.append(l['paid'])
                    hits.append(l['hits'])
            assert len(fees)==71
            times = np.array(firsts)
            out = dict(total=sum(l['paid'] for l in ledger),new=sum(fees),actions=sum(hits)/(71*32),
                       n80=times[:,0].mean(),sustain=times[:,1].mean(),miss=int(sum(times[:,0]==33)),
                       end=(times[:,1]<33).mean(),failed=int(sum(times[:,1]==33)))
            for j,chunk in enumerate(np.array_split(fees,4)):
                out[f'fee{j}'] = float(chunk.mean())
            for n in (0,1,2,4,8,16,32):
                out[f'by{n}'] = float((times[:,0]<=n).mean())
            rec.append(out)
        costs.append({k:records['stream'][-1][k]-records['fresh'][-1][k] for k in records['stream'][-1]})
    result.update(services={a:paired(z) for a,z in records.items()},fresh_gap=paired(costs),
                  fresh_speed=speed(logs,'stream','fresh',grid),step_gap=max_step)
    print('all games',result['games'],'largest step delta',max_step)
    print({k:v for k,v in result['fresh_gap'].items() if k in ('total','n80','actions')},result['fresh_speed'])
    (m.study.OUT/f'reef_{name}.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
