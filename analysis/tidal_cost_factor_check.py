"""Check reset identities, decode all geometric votes and audit the contribution of exact reuse."""
from hashlib import sha256
import json

import numpy as np

from analysis.dune_all_check import paired
from analysis.tidal_cost_check import paired_gap, speed, stats
from experiments import tidal_cost_factor as exp
from mqr.studies.dune_agent import H, FULL, single

study = exp.study
trial = study.trial
OUT = trial.OUT/'tidal_cost_factor_check.json'


def verify_geometry() -> dict:
    a, b, table = exp.core.table()
    x, y, packed = exp.packed_table()
    assert np.array_equal(a, x) and np.array_equal(b, y)
    points = []
    for ref in range(100):
        out = np.zeros(4950, dtype=np.uint8)
        for k in range(8):
            p = study.base.image(ref, k)
            d = np.array([(i//10-p//10)**2+(i%10-p%10)**2 for i in range(100)])
            out |= (d[b] < d[a]).astype(np.uint8) << k
        assert np.array_equal(table[ref], out) and np.array_equal(packed[ref], out)
        points.append([int(np.isin(out, (1 << i, 255 ^ (1 << i))).sum()) for i in range(8)])
    return dict(original=a.nbytes+b.nbytes+table.nbytes,
                packed=x.nbytes+y.nbytes+packed.nbytes, empty=points)


def decompose(rows: dict) -> dict:
    """Reconcile marginal expenses conditional on the already registered lag of a new edge."""
    costs = {j: {g: [] for g in ('new', 'known')} for j in range(1, 4)}
    for seed, r in rows.items():
        tasks = trial.schedule(int(seed))[0]
        main, baseline = r['isolate'], r['passive']
        for i, (c, _, _) in enumerate(tasks):
            if c.repeat >= 0:
                continue
            before, _, hits, _, receipts, _, _ = main['ledger'][i]
            ms = main['asked'][i]
            aux = sum({a, b} != {u, v} for a, b, u, v, _ in ms)
            assert before == FULL or single(before, H) == c.code//8
            k = 'new' if before == FULL else 'known'
            costs[1+i//91][k].append([len(receipts), aux, hits/32, len(baseline['ledger'][i][4]),
                                     receipts[-1][0] if receipts else 0])
    result = {}
    pooled = {}
    for j, by in costs.items():
        result[str(j)] = {}
        assert sum(map(len, by.values())) == 81*32
        for k, block in by.items():
            if block:
                p, aux, acc, ctrl, t = np.mean(block, axis=0)
                result[str(j)][k] = dict(count=len(block), paid=p, extra=aux, action=acc, passive=ctrl,
                                         final_query=t, saved=(ctrl-p)*len(block)/32)
    for k in ('new', 'known'):
        pooled[k] = np.mean([v[0] for j in (2, 3) for v in costs[j][k]])
    result['mix_saving'] = float((len(costs[2]['new'])-len(costs[3]['new']))*
                                  (pooled['new']-pooled['known'])/(32*81))
    return result


def main() -> None:
    raw = json.loads(study.FILE.read_bytes())
    addon = json.loads(exp.FILE.read_bytes())
    assert raw['inputs'] == study.inputs() and addon['inputs'] == exp.inputs()
    grid = np.array(raw['scores'])
    assert addon['scores'] == raw['scores'] and np.array_equal(grid, trial.prior.study.base.paper(study.PAPER))
    summaries = {k: [] for k in ('isolate', *exp.ARMS)}
    times = {k: [] for k in summaries}
    output = dict(geometry=verify_geometry(), stages=decompose(raw['rows']),
                  source=sha256(exp.FILE.read_bytes()).hexdigest())
    for seed in exp.SEEDS:
        tasks, other = trial.schedule(seed)
        rows = dict(isolate=raw['rows'][str(seed)]['isolate'], **addon['rows'][str(seed)])
        for a, b in (('isolate', 'reset'), ('fixed', 'fixed_reset')):
            assert rows[a]['ledger'][:91] == rows[b]['ledger'][:91]
            assert rows[a]['asked'][:91] == rows[b]['asked'][:91]
        for key in rows['isolate']:
            if key != 'clock':
                assert rows['isolate'][key] == rows['packed'][key], key
        for name, data in rows.items():
            s, n = stats('reset' if name.endswith('reset') else name, data, tasks, other, grid)
            summaries[name].append(s)
            times[name].append(n)
    output['totals'] = {k: paired(r) for k, r in summaries.items()}
    output['games'] = 2*273*len(exp.ARMS)*len(exp.SEEDS)
    output['comparisons'] = {}
    for a, b in (('isolate', 'reset'), ('isolate', 'fixed'), ('fixed', 'fixed_reset'), ('reset', 'fixed_reset')):
        item = paired_gap(summaries[a], summaries[b])
        item['speed'] = speed(times[a], times[b])
        output['comparisons'][a+'-'+b] = item
        print(a, b, item['metrics']['total'], item['gates'])
    print(output['stages'])
    if OUT.exists():
        assert json.loads(OUT.read_bytes()) == output
    else:
        OUT.write_text(json.dumps(output, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
