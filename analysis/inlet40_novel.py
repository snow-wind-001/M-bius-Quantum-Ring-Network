"""E40B/D post hoc audit of threshold crossings relative to the fixed board prior."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / 'results'
TOTAL = 120 * 3 * 120
PASS = TOTAL * 4 // 5


def checked(path: Path, digest: str) -> None:
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'changed input {path}')


def audit() -> dict:
    """Match each [student, lesson, paid step] count to the same untrained query."""
    results = {}
    for stage, arms in [('change', ('bank', 'weights', 'solo')), ('refresh', ('watch', 'recent'))]:
        name = 'inlet40_' + stage
        path = ROOT / f'{name}_score.json'
        score = json.loads(path.read_bytes())
        checked(path.with_suffix('.npz'), score['arrays'])
        checked(ROOT / 'inlet40_change_exam.json', score['exam'])
        seeds = sorted(map(int, score['cases']))
        assert seeds == list(range(40201, 40219))
        logs = []
        for seed in seeds:
            raw = ROOT / f'{name}_games' / f'{seed}.json'
            checked(raw, score['cases'][str(seed)])
            row = json.loads(raw.read_bytes())
            assert row['seed'] == seed
            logs.append(row['arms'])
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as data:
            if stage == 'change':
                lag = np.array(score['tasks'])
                assert lag.shape == (18, 9) and (lag > 0).sum() == 108
                fixed = data['prior_hits'].sum(-1)
                assert (fixed == fixed[:, :, :1]).all()
                prior = fixed[:, :, 0]
                original = data['bank_hits'].sum(-1)
            else:
                np.testing.assert_array_equal(data['bank_hits'].sum(-1), original)
            for arm in arms:
                hits = data[arm + '_hits'].sum(-1)
                paid = data[arm + '_paid']
                assert hits.shape == (18, 9, 17)
                start, end = hits[:, :, 0], hits[:, :, -1]
                passed = end >= PASS
                novel = passed & (prior < PASS)
                recovered = passed & (start < PASS)
                assert recovered.sum() == score['observed'][arm]['all']['learned']
                records = []
                for i, k in np.argwhere(recovered):
                    games = [g for g in logs[i][arm]['games'] if not g['review']]
                    events = [e for g in games[2*k:2*k+2] for e in g['events']]
                    idx = [j for j, e in enumerate(events) if e['buy']]
                    assert len(idx) == paid[i, k]
                    records.append(dict(seed=seeds[i], lesson=int(k)+1, lag_in_moves=int(lag[i,k])*4,
                                        prior=int(prior[i,k]), original=int(original[i,k,-1]),
                                        correct=hits[i,k,:len(idx)+1].tolist(),
                                        decisions=[j+1 for j in idx],
                                        forced=[events[j]['gain'] < .15 for j in idx]))
                results[arm] = dict(passed=int(passed.sum()), unique_over_prior=int(novel.sum()),
                                    prior_only=int(((prior >= PASS) & ~passed).sum()),
                                    change_end=float(end[lag > 0].mean() / TOTAL),
                                    change_pass=int(passed[lag > 0].sum()), crossings=records)
    return dict(pairs=TOTAL, threshold=PASS, prior_passed=int((prior >= PASS).sum()), arms=results)


if __name__ == '__main__':
    report = audit()
    target = ROOT / 'inlet40_novel.json'
    if target.exists():
        assert json.loads(target.read_bytes()) == report
    else:
        with target.open('x') as output:
            json.dump(report, output, indent=1, allow_nan=False)
    print(report)
