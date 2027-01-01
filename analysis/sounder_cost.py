"""Post hoc learning curves, paid tail risk and serial timings on archived streams."""
from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter_ns

import numpy as np

from analysis.sail_summary import paired
from experiments.sounder_study import OUT, Selector, caps, game, lock, schedule, seven


class Timed(Selector):
    def __init__(self, arm: str):
        super().__init__(arm if arm in ('off', 'soft') else 'learn',
                         arm if arm in ('table', 'queue') else 'edit')
        self.act_ns = []
        self.receipt_ns = []
        self.update_ns = []
        self.bytes_live = []

    def act(self, menus: list[tuple[int, int]]):
        start = perf_counter_ns()
        out = super().act(menus)
        self.act_ns.append(perf_counter_ns()-start)
        return out

    def receipt(self, correct: bool | None) -> None:
        start = perf_counter_ns()
        super().receipt(correct)
        if correct is not None:
            self.receipt_ns.append(perf_counter_ns()-start)

    def _promote(self) -> None:
        start = perf_counter_ns()
        super()._promote()
        self.update_ns.append(perf_counter_ns()-start)

    def measure(self) -> None:
        self.bytes_live.append(self.size() + self.reserve_bytes() + sum(
            a.nbytes for p in self.predicted for a in p if a is not None)
            + self.active.nbytes + sum(len(x)*x.itemsize for x in self.state.banks))


def duration(rows: dict, arm: str, seed: int) -> dict:
    tasks, _ = schedule(seed)
    limits = caps(seed, len(tasks), 0)
    keys = seven()
    s = Timed(arm)
    opening, closing = [], []
    digest = sha256()
    for i, c in enumerate(tasks):
        X = np.stack([keys[w] for w in c.task.text])
        start = perf_counter_ns()
        s.begin(X, limits[i])
        opening.append(perf_counter_ns()-start)
        s.measure()
        for g in range(3):
            record, _, _ = game(s, c.task, seed*500+3*i+g)
            digest.update(json.dumps(record, separators=(',', ':')).encode())
        start = perf_counter_ns()
        s.finish()
        closing.append(perf_counter_ns()-start)
        s.measure()
    assert digest.hexdigest() == rows[str(seed)][arm]['digest']
    return dict(act=s.act_ns, paid=s.receipt_ns, update=s.update_ns, begin=opening, finish=closing,
                payload_peak=max(s.bytes_live), proposal_peak=s.meter['peak_proposal'])


def burden(a: list, b: list) -> dict:
    """N80 for experienced a and continuously learning b, only at common new lessons."""
    def times(x):
        y = x['curve']
        return (y.find('1') if '1' in y else 49,
                y.rfind('0')+1 if x['formal'] and y.endswith('1') else 49)
    lookup = {x['i']: x for x in b}
    pairs = [(x, lookup[x['i']]) for x in a if x['i'] in lookup and x['kind'] in ('regular', 'exception')]
    assert all(x['cap'] == y['cap'] and x['kind'] == y['kind'] for x, y in pairs)
    values = np.array([(times(x), times(y)) for x, y in pairs])
    out = dict(n=len(pairs), reduced=sum(x['fee'] < y['fee'] for x, y in pairs),
               higher=sum(x['fee'] > y['fee'] for x, y in pairs))
    for i, key in enumerate(('first', 'stay')):
        x, y = values[:, :, i].T
        eligible = (x < 49) & (y > 0) & (y < 49)
        out[key] = dict(ratio=float(np.mean((y[eligible]-x[eligible])/y[eligible])),
                        eligible=int(sum(eligible)), faster=int(sum(x < y)), slower=int(sum(x > y)),
                        student_miss=int(sum(x == 49)), other_miss=int(sum(y == 49)),
                        difference=np.mean(y-x))
    return out


def main() -> None:
    data = json.loads((OUT/'sounder_study.json').read_text())
    assert data['inputs'] == lock()
    rows = data['rows']
    costs = {}
    for arm in ('off', 'learn', 'queue', 'table'):
        runs = [duration(rows, arm, i) for i in range(26101, 26104)]
        costs[arm] = {k: (max(r[k] for r in runs) if k.endswith('_peak') else
                     list(np.percentile(np.concatenate([r[k] for r in runs]), [50, 95])/1000.))
                      for k in runs[0]}
    comparisons = {}
    for arm in ('off', 'equal', 'cold', 'late'):
        values = [burden(r['learn']['ledger'], r[arm]['ledger']) for r in rows.values()]
        comparisons[arm] = {'n': sum(v['n'] for v in values),
                            'more_paid': sum(v['higher'] for v in values),
                            'less_paid': sum(v['reduced'] for v in values)}
        for key in ('first', 'stay'):
            comparisons[arm][key] = {k: (paired([v[key][k] for v in values])
                                              if k in ('ratio', 'difference') else sum(v[key][k] for v in values))
                                     for k in values[0][key]}
    (OUT/'sounder_cost.json').write_text(json.dumps(dict(costs=costs, paired=comparisons),
                                                   allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
