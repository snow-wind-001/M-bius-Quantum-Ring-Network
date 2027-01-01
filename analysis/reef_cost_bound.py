"""Ex post coding converse for immediate per-edge verification in the dispersed generator."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import heapq
import json
from math import comb

from experiments import reef_cost_compact as study
from experiments import reef_cost as trial


def minimum(e: Fraction) -> Fraction:
    """Binary prefix code for eight required leaves, even if a leaf has zero mass."""
    if not 0 <= e <= 1:
        raise ValueError('Invalid probability')
    weights = [1-e] + [e/7]*7
    heapq.heapify(weights)
    cost = Fraction()
    while len(weights) > 1:
        merged = heapq.heappop(weights) + heapq.heappop(weights)
        cost += merged
        heapq.heappush(weights, merged)
    return cost


@lru_cache(maxsize=66)
def expected(t: int) -> Fraction:
    """Average over exception locations among t already observed distinct related pairs."""
    if not 0 <= t < 66:
        raise ValueError('No remaining pair')
    cost = Fraction()
    for j in range(5):
        chance = Fraction(comb(t, j)*comb(66-t, 4-j), comb(66, 4))
        if chance:
            cost += chance*minimum(Fraction(4-j, 66-t))
    return cost


def account(tasks: list, related: set, ledger: list) -> dict:
    """Classify a course by graph connectivity before the first appearance of its edge."""
    components = {u: {u} for u in related}
    known = set()
    counters = {name: dict(n=0, paid=0, unresolved=0, bound=Fraction())
                for name in ('bridge', 'independent', 'cycle', 'return')}
    t = 0
    for entry in ledger:
        task = tasks[entry['i']]
        u, v = task.u, task.v
        pair = frozenset((u,v))
        if pair in known:
            name, price = 'return', 0
        elif u not in related:
            assert v not in related
            name, price = 'independent', 3
        else:
            if v not in components[u]:
                name, price = 'bridge', 3
                union = components[u] | components[v]
                for a in union:
                    components[a] = union
            else:
                name, price = 'cycle', expected(t)
            t += 1
        known.add(pair)
        items = counters[name]
        items['n'] += 1
        items['paid'] += entry['paid']
        items['bound'] += price
        items['unresolved'] += int(entry['left'] > 1)
    for v in counters.values():
        v['bound'] = float(v['bound'])
    assert counters['bridge']['n'] == 11 and counters['independent']['n'] == 15
    counters['all'] = {k: sum(x[k] for x in counters.values()) for k in counters['bridge']}
    return counters


def main() -> None:
    result = {}
    for suite in (trial, study):
        records = json.loads(suite.FILE.read_bytes())
        assert records['inputs'] == suite.inputs()
        output = {}
        for arm in suite.ARMS:
            costs = []
            for seed, row in records['rows'].items():
                tasks, _, connected = suite.protocol.schedule(int(seed), suite.WORLD)
                book = account(tasks, connected, row[arm]['ledger'])
                assert book['all']['paid'] == row[arm]['counts']['paid']
                costs.append(book)
            output[arm] = {
                name:{k:sum(r[name][k] for r in costs)/len(costs) for k in costs[0][name]}
                for name in costs[0]
            }
        result[suite.FILE.stem] = output
        print(suite.FILE.stem, output[suite.ARMS[0]], output[suite.ARMS[1]])
    target = trial.protocol.base.OUT/'reef_cost_bound.json'
    target.write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
