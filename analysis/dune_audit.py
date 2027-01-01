"""Cross-cohort consistency, historical variants and timing of the first check."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.dune_check import span
from experiments.dune_exception import schedule
from mqr.studies.buoyant_words import OUT
from mqr.studies.dune_agent import rotate

BATCHES = ('study','island','exception','all','consensus','early')


def read(tag: str) -> dict:
    return json.loads((OUT/f'dune_{tag}.json').read_bytes())


def main() -> None:
    results, old, paths = {}, np.zeros((4,4),int), {}
    for name in BATCHES:
        report = read('check' if name=='study' else name+'_check')
        raw = read(name)
        assert report['digest']==sha256((OUT/f'dune_{name}.json').read_bytes()).hexdigest()
        for file, code in raw['inputs'].items():
            assert sha256((OUT.parents[1]/file).read_bytes()).hexdigest()==code
        grid = np.array(raw['scores'])
        assert np.array_equal(grid>=.8,np.eye(32,dtype=bool))
        games, largest, max_drift = 0, np.max(grid-np.eye(32)), 0.
        assert len(raw['rows'])==32
        for seed,environments in raw['rows'].items():
            for row in (environments.values() if name in ('all','consensus') else [environments]):
                for a, record in row.items():
                    max_drift = max(max_drift,record['drift'])
                    games += len(record['ledger'])*2
                    assert record['drift']<1e-8
                    for e in record['ledger']:
                        assert len(e['trace'])==e['paid']+1<=33
                        assert 0<=e['hits']<=32 and 1<=e['left']<=32
                        if e['left']==1:
                            assert e['after']==e['code']
                    if name=='exception':
                        if a=='forest':
                            for t,p in zip(schedule(int(seed))[0][:10],record['exams'][-1]['altered']):
                                assert t.code%8==p%8
                                old[t.code//8,p//8]+=1
                        for x in record['ledger']:
                            if x['i']<10 or x['i']%10>=8 or len(x['path'])<2:
                                continue
                            group = 'independent' if x['i']//10==2 else (
                                'exception' if x['exception'] else 'regular')
                            stats = paths.setdefault(a,{}).setdefault(group,[0,0,0,0])
                            stats[0]+=1
                            stats[1]+=int(rotate(x['path'])==x['code']%8)
                            stats[2]+=x['active']
                            stats[3]+=x['active'] and x['proposed']==x['code']%8
        assert games==report['games']
        results[name] = dict(games=games,offdiag=largest,drift=max_drift)
    stats = {}
    for name in ('early','late_early','vote','forest','half','separate'):
        history = []
        for row in raw['rows'].values():
            for x in row[name]['ledger']:
                if x['i']>=10 and not x['repeat']:
                    first,stable = span(x['trace'],x['code'],grid)
                    history.append([x['paid'],first,stable,x['first_query'],x['active'],x['exception']])
        t = np.array(history)
        subset = t[(t[:,4]==1)&(t[:,5]==1)]
        stats[name] = dict(count=len(t),paid=int(t[:,0].sum()),miss=int((t[:,1]==33).sum()),
            failed=int((t[:,2]==33).sum()),zero=int((t[:,1]==0).sum()),
            first=[float((t[:,1]<=k).mean()) for k in (0,1,2,4,8,16,32)],
            active_exceptions=len(subset),first_question=int(subset[:,3].sum()))
    room = {k:dict(games=2*len(x['row']['ledger']),total=x['row']['state']['total'],
                   paid=x['row']['state']['paid'],hits=sum(t['hits'] for t in x['row']['ledger']))
            for k,x in read('room')['data'].items()}
    data = dict(batches=results,games=sum(g['games'] for g in results.values()),
                altered=old.tolist(),paths=paths,final=stats,room=room)
    (OUT/'dune_audit.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print(data['games'],old,stats['early'])


if __name__=='__main__':
    main()
