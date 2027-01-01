"""Check the timing of independent challenges and the full E28F price."""
from hashlib import sha256
import json

import numpy as np

from analysis.dune_all_check import compare, paired, series
from analysis.dune_consensus_check import speed
from experiments.dune_early import ARMS, FILE, SEEDS, inputs, protocol


def main() -> None:
    data = json.loads(FILE.read_bytes())
    grid = protocol.base.paper(2822000)
    assert np.array_equal(grid,data['scores']) and inputs()==data['inputs']
    assert list(map(int,data['rows']))==list(SEEDS)
    out = dict(digest=sha256(FILE.read_bytes()).hexdigest(),games=0,passing=int((grid>=.8).sum()))
    stats = {a:[] for a in ARMS}
    for seed, record in data['rows'].items():
        assert record['early']['digest']==record['early_queue']['digest']==record['early_table']['digest']
        queries,exceptions,nodes = protocol.schedule(int(seed),'dispersed')
        for a in ARMS:
            student = record[a]
            obj = series(student,a,queries,exceptions,nodes,grid)
            counts = student['counts']
            assert obj['total']==counts['paid'] and not obj['wrong']
            ex = [r for r in student['ledger'] if r['i']>=10 and r['exception']]
            active = [r for r in ex if r['active']]
            obj.update(seconds=student['time'],slots=counts['slots']/counts['boards'],
                       sooner=counts.get('sooner',0),panels=counts.get('panels',0),
                       first_query=np.mean([r['first_query'] for r in ex]),
                       active_n=len(active),active_sum=sum(r['first_query'] for r in active),
                       active_hits=sum(r['hits'] for r in active))
            stats[a].append(obj)
            out['games'] += counts['boards']
    diff = {}
    for a in ARMS[1:]:
        q = compare(stats['early'],stats[a])
        q['cost_and_safety'] = bool(q['passed'] and q['delta']['exceptions_all_actions'][1]>=-.03
                                    and q['delta']['exceptions_actions'][1]>=-.03)
        q['speed'] = speed(data['rows'],'early',a,grid)
        diff[a] = q
    out.update(stats={a:paired(v) for a,v in stats.items()},diff=diff)
    (protocol.base.OUT/'dune_early_check.json').write_text(json.dumps(out,allow_nan=False,
                                                                     separators=(',',':'))+'\n')
    print('verified',out['games'],out['passing'])


if __name__ == '__main__':
    main()
