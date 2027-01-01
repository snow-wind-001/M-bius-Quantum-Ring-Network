"""Post hoc. Freeze E40B choices and compare two teacher frames without retraining."""
from __future__ import annotations

import json

import numpy as np

from analysis.inlet40_change_audit import panel, tasks
from analysis.strait41_repeat import DATA, EXAM, L, R, RAW, digest, votes

SCORES = DATA / 'inlet40_change_score.json'
OUT = DATA / 'strait41_repeat_transfer.json'


def cross() -> dict:
    """Recompute the paired change of student-minus-prior under reflected teacher labels."""
    source = json.loads(SCORES.read_bytes())
    assert source['arrays'] == digest(SCORES.with_suffix('.npz')) and source['exam'] == digest(EXAM)
    points = np.array([r['points'] for r in json.loads(EXAM.read_bytes())['panels']])
    records = json.loads(RAW.read_bytes())['cases']
    _, features, original, ties = panel()
    labels = {}
    for name in ('raw', 'reflected'):
        grids = np.array([[g[name] for g in case['grids']] for case in records])
        y, d = votes(grids, points)
        labels[name] = y.reshape(360, 9, 120).transpose(1, 0, 2)
        if name == 'raw':
            np.testing.assert_array_equal(original, labels[name])
            np.testing.assert_array_equal(ties, (d == 0).reshape(360, 9, 120).transpose(1, 0, 2))
    target, query = np.array([tasks(seed) for seed in range(40201, 40219)]).transpose(2, 0, 1)
    np.testing.assert_array_equal(target // 3, source['tasks'])
    scores = {}
    with np.load(SCORES.with_suffix('.npz'), allow_pickle=False) as data:
        for model in ('prior', 'bank'):
            weights = data[model+'_end']
            count = {k: np.empty((18, 9, 120), np.int64) for k in labels}
            for i, j in np.ndindex(target.shape):
                y = features[query[i, j]] @ weights[i, j]
                pred = y[:, R] - y[:, L] > 1e-12
                for name, truth in labels.items():
                    hits = (pred == truth[target[i, j]])
                    count[name][i, j] = hits.reshape(120, 360).sum(1)
            np.testing.assert_array_equal(data[model+'_hits'][:, :, -1], count['raw'])
            for name in labels:
                scores[model+'_'+name] = count[name]
    rng = np.random.default_rng(410418)
    students = rng.multinomial(18, np.full(18, 1/18), 2500)
    openings = rng.multinomial(120, np.full(120, 1/120), 2500)
    report = {}
    for section, mask in [('all', target >= 0), ('level', target < 3), ('change', target >= 3)]:
        n = int(mask.sum())
        np.testing.assert_array_equal(mask.sum(1), np.full(18, n//18))
        values = {}
        passed = {}
        for key, counts in scores.items():
            totals = (counts * mask[..., None]).sum(1)
            drawn = ((students @ totals) * openings).sum(1)
            values[key] = np.r_[totals.sum(), drawn] / (n*43200)
            passed[key] = int((counts[mask].sum(1) >= 34560).sum())
        values['gap'] = values['bank_raw'] - values['prior_raw']
        values['mirror_gap'] = values['bank_reflected'] - values['prior_reflected']
        values['gap_change'] = values['mirror_gap'] - values['gap']
        report[section] = dict(n=n, passed=passed,
                               stats={k: [float(v[0]), *np.quantile(v[1:], [.025, .975]).tolist()]
                                      for k, v in values.items()})
    return dict(scores=digest(SCORES), raw=digest(RAW), effects=report)


if __name__ == '__main__':
    results = cross()
    if OUT.exists():
        assert json.loads(OUT.read_bytes()) == results
    else:
        with OUT.open('x') as file:
            json.dump(results, file, indent=1, allow_nan=False)
    print(results['effects'])
