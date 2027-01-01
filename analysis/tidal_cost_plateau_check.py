"""Audit new graph costs once the recurring teacher vocabulary is exhausted."""
import json
from hashlib import sha256

import numpy as np

from analysis.dune_all_check import paired
from analysis.tidal_cost_check import replay
from experiments import tidal_cost_plateau as trial

OUT = trial.trial.OUT/'tidal_cost_plateau_check.json'


def stats(rows: list, data: dict) -> dict:
    fees = aux = 0
    points = []
    for (t, _, _), r, q in zip(rows, data['ledger'][-91:], data['asked'][-91:], strict=True):
        replay(r, t.code)
        assert len(q) == len(r[4])
        fees += len(q)
        aux += sum({a, b} != {u, v} for a, b, u, v, _ in q)
        if t.repeat < 0:
            points.append([len(q), r[2]/32, r[3][-1] == t.code, r[1].bit_count() == 1])
    assert len(points) == 81
    per, action, end, full = np.mean(points, axis=0)
    return dict(total=fees, extra=int(aux), price=fees+.20*aux, per=per, action=action, end=end, full=full)


def main() -> None:
    obj = json.loads(trial.FILE.read_bytes())
    assert obj['inputs'] == trial.inputs()
    results = dict(source=sha256(trial.FILE.read_bytes()).hexdigest(), games=32*3*91*2)
    totals, diffs, final, unchanged = {}, {}, [], []
    for seed in trial.SEEDS:
        tasks = trial.trial.schedule(seed)[0]
        new = trial.schedule(seed)
        net = []
        for arm in trial.ARMS:
            old = trial.past()[str(seed)][arm]
            row = obj['rows'][str(seed)][arm]
            if 'lexicon' in row:
                brief = stats(new, row['lexicon'])
                unchanged.append(sum(x == y and a == b for x, y, a, b in zip(
                    row['lexicon']['ledger'], row['full']['ledger'], row['lexicon']['asked'],
                    row['full']['asked'], strict=True)))
                totals.setdefault('lexicon', []).append(brief)
            before = stats(tasks[-91:], old)
            after = stats(new, row['full'])
            diffs.setdefault(arm, []).append({k: after[k]-v for k, v in before.items()})
            pred = np.array(old['held']+row['full']['held'])
            assert pred.shape == (347, 8)
            scores = (pred == [t.code for t, _, _ in tasks[10:18]]).mean(1)
            after.update(fall=scores[0]-scores.min(), oldend=scores[-1],
                         total4=sum(len(t) for t in old['asked'])+after['total'])
            after['price4'] = after['total4']+.2*(old['snapshots'][-1]['count']['extra']+after['extra'])
            totals.setdefault(arm, []).append(after)
            net.append(after)
        final.append({k: net[0][k]-net[1][k] for k in net[0]})
    results.update(equal=sum(unchanged), fees=paired(final), stats={k: paired(v) for k, v in totals.items()},
                   change={k: paired(v) for k, v in diffs.items()})
    print('Identical lexicon courses', sum(unchanged), results['fees']['total4'], results['change']['isolate'])
    if OUT.exists():
        assert json.loads(OUT.read_bytes()) == results
    else:
        OUT.write_text(json.dumps(results, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
