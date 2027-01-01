"""Cross-check realized receipts, continuation prefixes and conditional transfer in E44."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / 'results'


def ledger(phase: str) -> dict:
    """Read each paid decision once. Replayed prefixes in C are not new games."""
    records = [json.loads(p.read_bytes())['record']
               for p in sorted((DATA / ('quay44_' + phase)).glob('*.json'))]
    games = [game for row in records for game in row['games']]
    teaching, review, choices, fields, updates = [], [], [], [], []
    calls = 0
    steps = []
    for game in games:
        assert game['history'][-2:] == [100, 100] and len(game['events']) == 8
        for e in game['events']:
            assert not (game['review'] and e['buy'])
            assert (e['bit'] is not None) == (game['review'] or e['buy'])
            assert (e['change'] is not None) == e['buy']
            calls += e['calls']
            choices.append(e['ns'][0])
            fields.append(e['field_ns'])
            if e['buy']:
                teaching.append(e['act'] == e['bit'])
                steps.append(e['change'][0])
                updates.append(e['ns'][2])
            if game['review']:
                review.append(e['act'] == e['bit'])
    assert min(steps) > 1.e-12
    return dict(files=len(records), games=len(games), moves=sum(len(g['history']) for g in games),
                actions=len(choices), paid=[sum(teaching),len(teaching)], review=[sum(review),len(review)],
                calls=calls, median_step=float(np.median(steps)),
                median_ms=[float(np.median(x)/1.e6) for x in (choices,fields,updates)])


def transfer(a: np.ndarray, b: np.ndarray) -> dict:
    """First passage for paired [student, lesson, time] Boolean panels."""
    n = a.shape[-1]
    assert a.shape == b.shape
    cost = [np.where(hit, np.arange(n), n).min(-1) for hit in (a,b)]
    x, y = cost
    eligible = (x < n) & (y < n) & (y > 0)
    return dict(cumulative=[np.bincount(v.ravel(), minlength=n+1).cumsum()[:n].tolist()
                            for v in cost],
                both=int(((x < n) & (y < n)).sum()), neither=int(((x == n) & (y == n)).sum()),
                experienced_only=int(((x < n) & (y == n)).sum()),
                fresh_only=int(((x == n) & (y < n)).sum()), eligible=int(eligible.sum()),
                conditional_gain=float(((y[eligible]-x[eligible])/y[eligible]).mean())
                if eligible.any() else None)


def main() -> None:
    summary = {}
    for phase in ('games','cycle_games','fold_games'):
        summary[phase] = ledger(phase)
    with np.load(DATA/'quay44_cycle.npz', allow_pickle=False) as b, np.load(
            DATA/'quay44_fold.npz', allow_pickle=False) as c:
        np.testing.assert_array_equal(c['archive_counts'][:,:18], b['linked_hits'][:,:,-1])
        np.testing.assert_array_equal(c['archive_paid'][:,:18], b['linked_paid'])
        hits = [b[m+'_hits'].sum(-1) >= 34560 for m in ('linked','solo')]
        summary['full'] = transfer(*hits)
        summary['late'] = transfer(*(x[:,9:] for x in hits))
    stats = json.loads((DATA/'quay44_fold.json').read_bytes())
    for k in ('games','actions','calls','paid','review'):
        assert summary['fold_games'][k] == stats['ledger'][k]
    errors = []
    for seed in range(44201,44219):
        prefix = (DATA/f'quay44_cycle_games/{seed}_linked.json').read_bytes()
        obj = json.loads((DATA/f'quay44_fold_games/{seed}.json').read_bytes())
        assert obj['prefix'] == sha256(prefix).hexdigest()
        errors.append(obj['record']['error'])
    summary['max_conversion_error'] = max(errors)
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
