"""Check the second and later cohorts, including the deployment-time course boundary."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from analysis.dune_check import evaluate
from experiments.dune_island import ARMS, SEEDS, FILE, inputs, run, base
from mqr.studies.dune_agent import rotate


def verify(path, seeds, arms, job, grid, sources):
    raw = json.loads(path.read_bytes())
    assert raw['inputs'] == sources and list(map(int, raw['rows']))==list(seeds)
    assert np.array_equal(grid, raw['scores'])
    counts = {a:[[0]*6 for _ in range(6)] for a in arms}
    games = 0
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s, a, item in pool.map(job, [(s,a) for s in seeds for a in arms]):
            old = raw['rows'][str(s)][a]
            assert old.keys()==item.keys() and all(old[k]==item[k] for k in old if k!='elapsed')
            assert old['drift']<1e-8
            games += old['count']['boards']
            for row in old['ledger']:
                i = row['i']
                if i%10 >= 8 and i>=10:
                    continue
                pred = row['proposed']
                active = row['active']
                right = pred==row['code']%8
                p = row['path']
                order = bool(p) and rotate(p)!=rotate(p,True)
                for j, v in enumerate((active, active and right, order,
                                       row['left']>1, not row['hold'], row['trace'][-1]!=row['after'])):
                    counts[a][i//10][j]+=int(v)
    return raw, games, counts


def main() -> None:
    raw, games, counts = verify(FILE, SEEDS, ARMS, run, base.paper(2807000), inputs())
    for s, row in raw['rows'].items():
        assert row['island']['digest']==row['table']['digest']==row['queue']['digest']
        assert all(sum(x['paid'] for x in row[a]['ledger'][:10])==60
                   for a in ARMS if a not in ('adaptive','reset','late'))
        assert [r['code'] for r in row['island']['ledger'] if r['i']>=10 and r['i']%10<8]==[
            r['code'] for r in row['shuffle']['ledger'] if r['i']>=10 and r['i']%10<8]
    val = evaluate(raw, ARMS, 'island')
    val['adaptive'] = evaluate(raw, ('adaptive','late','reset','island'), 'adaptive')['diff']
    val.update(games=games,digest=sha256(FILE.read_bytes()).hexdigest(),
               passing=int((np.asarray(raw['scores'])>=.8).sum()),streams=len(SEEDS),counts=counts)
    (base.OUT/'dune_island_check.json').write_text(json.dumps(val,allow_nan=False,indent=2)+'\n')
    print('verified', games, val['passing'], flush=True)


if __name__ == '__main__':
    main()
