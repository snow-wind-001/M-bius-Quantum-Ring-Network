"""Regrade E10c with identical factorization across the three representation controls."""
from __future__ import annotations

import json
import numpy as np

from experiments.orbit_query import (CACHE, DATA, ROOT, TEXT, inputs, load, version, panel, metrics,
                                     deploy, route)


def main() -> None:
    with np.load(CACHE, allow_pickle=False) as bank:
        if bank['text'].tolist() != TEXT:
            raise ValueError('Question mismatch')
        keys = {k: bank[k] for k in ('cue', 'lexical', 'last', 'bag')}
    event = inputs()[0]
    raw = json.loads((ROOT/'analysis/results/orbit_query.json').read_text())
    rows = []
    for student in raw['students']:
        seed, source = student['seed'], student['source']
        book = load((DATA/f'weave_banks_{source}.e9').read_bytes(), version()).book
        episodes = panel(seed)
        test = np.vstack([ep.moves for ep in episodes])
        oracle = np.concatenate([ep.truth[:, :, :2] for ep in episodes]).reshape(-1, 6)
        pred = np.stack([deploy(book, event, test, k) for k in range(12)], axis=1)
        counts = 16*np.bincount(student['order'])
        row = {}
        for name, x in keys.items():
            for policy in ('joint', 'split'):
                selected = route(x, np.asarray(student['votes']), counts, policy)
                result = metrics(selected, pred, oracle)
                if policy == 'joint' or name == 'cue':
                    old = student['modes']['split' if policy == 'split' else name]['exams'][-1]
                    if old != result:
                        raise AssertionError('Unexpected original profile')
                row[name+'_'+policy] = result
        rows.append(row)
    indices = np.random.default_rng(10581).integers(32, size=(10000, 32))
    summary = {}
    for method in rows[0]:
        summary[method] = item = {}
        for g in ('seen', 'near', 'far', 'new', 'held'):
            item[g] = {}
            for key in ('slot', 'accuracy'):
                x = np.array([r[method][g][key] for r in rows])
                d = np.array([r['cue_split'][g][key] for r in rows])-x
                item[g][key] = float(x.mean())
                item[g]['split_minus_'+key] = [float(d.mean()), *np.quantile(
                    d[indices].mean(1), [.025, .975]).tolist()]
        print(method, item['held'])
    out = ROOT/'analysis/results/orbit_query_check.json'
    out.write_text(json.dumps(dict(summary=summary, rows=rows), separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    main()
