"""Reconcile E28E without changing the scoring gates after looking at the trials."""
from hashlib import sha256
import json

import numpy as np

from analysis.dune_all_check import compare, paired, series
from analysis.dune_check import span
from experiments.dune_consensus import ARMS, FILE, SEEDS, inputs, protocol

COMPARISONS = (('vote','forest'),('vote','late_vote'),('vote','separate'),('vote','fixed'),
               ('late_vote','late'),('forest','late'))


def speed(rows: dict, a: str, b: str, grid: np.ndarray) -> dict:
    samples, pairs = [], 0
    for records in rows.values():
        def time(name):
            return np.array([span(q['trace'],q['code'],grid)[0] for q in records[name]['ledger']
                             if q['i']>=10 and not q['repeat']])
        new, ref = time(a), time(b)
        valid = (ref!=0)&(ref<33)&(new<33)
        if valid.any():
            pairs += int(valid.sum())
            samples.append(dict(g=float(np.mean(1-new[valid]/ref[valid]))))
    return dict(pairs=pairs,students=len(samples),g=paired(samples)['g'] if samples else None)


def main() -> None:
    data = json.loads(FILE.read_bytes())
    grid = protocol.base.paper(2818000)
    assert np.array_equal(grid,data['scores']) and inputs()==data['inputs']
    assert list(map(int,data['rows']))==list(SEEDS)
    out = dict(digest=sha256(FILE.read_bytes()).hexdigest(),games=0,passing=int((grid>=.8).sum()),worlds={})
    for world in protocol.WORLD:
        rows = {s:r[world] for s,r in data['rows'].items()}
        stats = {a:[] for a in ARMS}
        for seed,record in rows.items():
            assert record['vote']['digest']==record['vote_queue']['digest']==record['vote_table']['digest']
            queries,exceptions,nodes = protocol.schedule(int(seed),world)
            for a in ARMS:
                student = record[a]
                obj = series(student,a,queries,exceptions,nodes,grid)
                counts = student['counts']
                assert obj['total']==counts['paid'] and not obj['wrong']
                obj.update(seconds=student['time'],slots=counts['slots']/counts['boards'],
                           panels=counts.get('panels',0),split=counts.get('split',0),
                           plurality=counts.get('plurality',0))
                stats[a].append(obj)
                out['games'] += counts['boards']
        diff = {}
        for a,b in COMPARISONS:
            q = compare(stats[a],stats[b])
            q['cost_and_safety'] = bool(q['passed'] and q['delta']['exceptions_all_actions'][1]>=-.03
                                         and q['delta']['exceptions_actions'][1]>=-.03)
            q['speed'] = speed(rows,a,b,grid)
            diff[a+'_'+b] = q
        out['worlds'][world] = dict(stats={a:paired(v) for a,v in stats.items()},diff=diff)
    f = protocol.base.OUT/'dune_consensus_check.json'
    f.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')
    print('verified',out['games'],out['passing'])


if __name__ == '__main__':
    main()
