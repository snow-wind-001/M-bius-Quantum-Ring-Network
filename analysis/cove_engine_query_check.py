"""Engine B accounting from physical receipts, paid milestones and held-out curves."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from analysis.pier_engine_check import AT, BASE, digest
from experiments.reef_engine_dev import save

OUT = BASE / 'cove_engine_query_check.json'


def tally(path: list, counter: Counter, threshold: float) -> list:
    """Read observed cards and refusals only. Never impute a declined outcome."""
    counts = [0]
    for g in path:
        assert g['history'][-2:] == [100, 100]
        counter['complete'] += 1
        for k, (t, e) in enumerate(zip(AT, g['events'], strict=True)):
            assert e['choices'][e['pick']] == g['history'][t]
            if g['review']:
                assert e['ranks'] is not None and not e['buy'] and e['step'] == 0.
                counter['audit'] += 1
                continue
            if e['buy']:
                assert e['ranks'] is not None and e['step'] > 0.
                counter['paid'] += 1
            else:
                assert e['ranks'] is None and e['step'] == 0.
                counter['skipped'] += 1
            if k % 2 == (g['j'] % 7) // 3:
                counts.append(counts[-1] + int(e['buy']))
            else:
                assert not e['buy'] and e.get('gain') is None
            if e.get('gain') is not None:
                assert (e['gain'] >= threshold) == e['buy']
    return counts


def milestones(row: dict, counts: list) -> tuple:
    assert counts == row['costs']
    vals = np.array(row['curve'])
    first = next((n for n, v in zip(counts, vals, strict=True) if v >= .80), 25)
    stable = next((n for i, n in enumerate(counts) if min(vals[i:]) >= .80), 25)
    assert first == row['n80'] and stable == row['stable']
    for curve in ('curve', 'old_curve'):
        changes = np.diff(row[curve])
        assert np.all(changes[np.diff(counts) == 0] == 0.)
    return first, stable


def main() -> None:
    raw_path = BASE / 'cove_engine_query_games.json'
    score_path = BASE / 'cove_engine_query.json'
    raw = json.loads(raw_path.read_text())
    score = json.loads(score_path.read_text())
    assert digest(raw_path) == score['raw']
    ledgers = {}
    summary = {}
    for mode in score['games']:
        counter = Counter()
        records = []
        for i, seed in enumerate(score['seeds']):
            games = raw['streams'][str(seed)]['paths'][mode]
            counts = tally(games, counter, raw['price'])
            if mode == 'common':
                assert counts[-1] == 24
                continue
            row = score['trials'][mode][i]
            records.append([counts[-1], *milestones(row, counts), row['initial']])
        for k, v in counter.items():
            assert score['games'][mode][k] == v
        ledgers[mode] = counter
        if records:
            costs, first, stable, initial = np.array(records).T
            summary[mode] = dict(histogram={int(k): int(v) for k, v in Counter(costs).items()},
                                 first=int((first < 25).sum()), end=int((stable < 25).sum()),
                                 lost=int(((initial > 0) & (stable == 25)).sum()),
                                 learned=int(((initial == 0) & (stable < 25)).sum()),
                                 initial=int(initial.sum()), average=float(costs.mean()))
    ledger = sum(ledgers.values(), Counter())
    assert ledger['complete'] == 1320
    assert ledger['audit'] == 2496
    assert sum(ledger[k] for k in ['audit', 'paid', 'skipped']) == 1320 * 8
    report = dict(code=digest(Path(__file__)), score=digest(score_path), ledger=ledger,
                  exams=sum(map(len, raw['tests'].values())), details=summary)
    save(OUT, report)
    print(report)


if __name__ == '__main__':
    main()
