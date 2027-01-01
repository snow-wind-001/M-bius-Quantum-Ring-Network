"""Paired old/new estimates after recalculating thresholds within each resample."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import strait46_guard_exam as exam
from analysis.tide43_budget import deadline

run = exam.run
OUT = run.DATA/'strait46_guard.json'
SEED = 380013
STAGES = dict(all=np.arange(18), first=np.arange(3), change=np.r_[3:6, 9:12],
              recovery=np.r_[6:9, 12:15], novel=np.arange(15, 18))
SCALE = 43200


def sampling_weights() -> tuple[np.ndarray, np.ndarray]:
    """Shared E45 user and opening pairs, row zero is the observed sample."""
    gen = np.random.default_rng(SEED)

    def rows(n: int) -> np.ndarray:
        return np.vstack((np.ones(n, int), gen.multinomial(n, np.full(n, 1./n), 2500)))

    return rows(18), rows(120).astype(float)


def slices(hits: np.ndarray, fees: np.ndarray) -> tuple:
    """Current [18,18,5,120] and future ragged observations for the first 15 lessons."""
    stop = fees.cumsum(axis=1)
    number = stop[:, -1:]
    current = stop[:, :, None]-fees[:, :, None]+np.minimum(fees[:, :, None], np.arange(5))
    user, lesson = np.indices(fees.shape)
    values = hits[user[:, :, None], lesson[:, :, None], current]
    times = np.arange(hits.shape[2])[None, None, :]
    valid = (times >= stop[:, :15, None]) & (times <= number[:, :, None])
    stale = hits[:, :15][valid]
    starts = np.r_[0, valid.sum(2).ravel().cumsum()[:-1]]
    ends = np.r_[starts[1:], len(stale)]-1
    np.testing.assert_array_equal(stale[starts], values[:, :15, -1].reshape(-1, 120))
    return values, stale, starts, ends


def statistics(fresh: np.ndarray, worst: np.ndarray, final: np.ndarray, w: np.ndarray) -> dict:
    """Per-draw estimates. All quantities contain all failures and stopped paths."""
    initial, stable = deadline(fresh)
    outcome = fresh[..., -1]
    retained = outcome[:, :, :15]
    drop = retained-worst
    if np.any(drop < 0):
        raise ValueError('missing closure score')
    n = w.shape[1]

    def average(values: np.ndarray) -> np.ndarray:
        return (values*w[:, :, None]).sum(axis=(1, 2))/(n*values.shape[2])

    result = dict(old_loss=average(drop)/SCALE, old_min=average(worst)/SCALE,
                  old_maxloss=average(drop.max(2, keepdims=True))/SCALE,
                  old_end=average(final)/SCALE, old_initial=average(retained)/SCALE,
                  old_secure=average(worst >= exam.THRESHOLD),
                  old_pass=average(retained >= exam.THRESHOLD))
    for group, ids in STAGES.items():
        for name, values in (('first', initial), ('stable', stable),
                             ('score', outcome/SCALE), ('pass', outcome >= exam.THRESHOLD)):
            result[f'{group}_{name}'] = average(values[:, :, ids])
    return result


def draws(hits: np.ndarray, fees: np.ndarray, users: np.ndarray, boards: np.ndarray) -> dict:
    """Re-score every snapshot before finding the lowest held-out accuracy."""
    values, stale, starts, ends = slices(hits, fees)
    fresh_grid = values.reshape(-1, 120).astype(float)
    old_grid = stale.astype(float)
    batches = []
    for low in range(0, len(users), 48):
        w, samples = users[low:low+48], boards[low:low+48]
        a = samples@fresh_grid.T
        b = samples@old_grid.T
        if not (np.all(a == np.rint(a)) and np.all(b == np.rint(b))):
            raise ValueError('inexact event count')
        new = a.reshape(-1, 18, 18, 5)
        worst = np.minimum.reduceat(b, starts, axis=1).reshape(-1, 18, 15)
        final = b[:, ends].reshape(-1, 18, 15)
        batches.append(statistics(new, worst, final, w))
    return {k: np.concatenate([v[k] for v in batches]) for k in batches[0]}


def ledger(training: dict, name: str, hit: np.ndarray) -> dict:
    """Aggregate paid prequential performance, step norms, protected drift and failures."""
    fees = training[name+'_paid']
    mask = np.arange(72)[None, :] < fees.sum(1)[:, None]
    steps = training[name+'_steps'][mask]
    series = dict(zip(run.STATS, steps.T, strict=True))
    anchor = training[name+'_archived'][:, :, -1] > 5.e-8
    n, raw = series['norm'], series['raw']
    scores, stale, starts, _ = slices(hit, fees)
    worst = np.minimum.reduceat(stale.sum(-1), starts).reshape(18, 15)
    passed = scores.sum(-1) >= exam.THRESHOLD
    drops = (scores[:, :15, -1].sum(-1)-worst)/SCALE
    return dict(n=len(n), accepted=int((n > 0.).sum()), rejected=int((n == 0.).sum()),
                tiny=int((n < 1.e-3).sum()), capped=int(series['capped'].sum()),
                step_percentiles=np.percentile(n, [5, 50, 95]).tolist(),
                step_sum=float(n.sum()), ratio=float(n.sum()/raw.sum()),
                active=int(anchor.sum()), checked=int(series['active'].sum()),
                max_rank=int(series['rank'].max()), max_drift=float(series['drift'].max()),
                proposal_conflicts=int((series['conflict'] > 0).sum()),
                violated_steps=int((series['reversed'] > 0).sum()),
                violations=int(series['reversed'].sum()),
                error=float(series['residual'].mean()), peak=int(training[name+'_peak'].max()),
                prequential=int(training[name+'_correct'][mask].sum()),
                worst_by_student=drops.max(1).tolist(), maximum=float(drops.max()),
                old_at_close=int(passed[:, :15, -1].sum()),
                old_kept=int((worst >= exam.THRESHOLD).sum()),
                passed={k: int(passed[:, ids, -1].sum()) for k, ids in STAGES.items()},
                cumulative={k: np.maximum.accumulate(passed[:, ids], 2).sum((0, 1)).tolist()
                            for k, ids in STAGES.items()})


def interval(draws: dict) -> dict:
    return {k: run.prior.interval(v) for k, v in draws.items()}


def gate(diff: dict, checks: dict) -> dict:
    """The predeclared joint rule. No test of the ring vs a direct table here."""
    return dict(less_drop=diff['old_loss'][2] < 0., higher_floor=diff['old_min'][1] > 0.,
                novel_time=diff['novel_stable'][2] <= .25, novel_score=diff['novel_score'][1] > -.01,
                novel_pass=diff['novel_pass'][1] >= -.05, steps=checks['accepted'] >= .95*checks['n'],
                length=checks['ratio'] >= .75, verified=checks['max_drift'] < 1.e-8 and
                checks['violations'] == 0)


def sources() -> dict:
    exam_record = json.loads(exam.OUT.read_bytes())
    array = exam.OUT.with_suffix('.npz')
    run.prior.check(exam_record['sources'] == exam.verify_inputs(), 'unrecognized exam inputs')
    run.prior.check(run.digest(array) == exam_record['arrays'], 'changed observations')
    files = [exam.OUT, array, run.OUT, run.OUT.with_suffix('.npz'), Path(__file__),
             run.ROOT/'analysis/tide43_budget.py']
    return {str(p.relative_to(run.ROOT)): run.digest(p) for p in files}


def main() -> None:
    before = sources()
    users, boards = sampling_weights()
    effects, accounts, report = {}, {}, {}
    with (np.load(exam.OUT.with_suffix('.npz'), allow_pickle=False) as observations,
          np.load(run.OUT.with_suffix('.npz'), allow_pickle=False) as training):
        for arm in run.ARMS:
            scores = observations[arm]
            effects[arm] = draws(scores, observations['paid'], users, boards)
            accounts[arm] = ledger(training, arm, scores)
            report[arm] = interval(effects[arm])
            print(arm, flush=True)
    contrasts, gates = {}, {}
    for access in ('id', 'public'):
        for primary in ('lift', 'project'):
            for other in ('plain', 'replay', 'scale', 'project'):
                if primary == other:
                    continue
                left, right = f'{access}_{primary}', f'{access}_{other}'
                key = f'{left}_vs_{other}'
                contrasts[key] = interval({k: v-effects[right][k] for k, v in effects[left].items()})
                gates[key] = gate(contrasts[key], accounts[left])
    run.prior.check(before == sources(), 'scoring inputs changed')
    result = dict(seed=SEED, draws=2500, sources=before, ledger=accounts, estimates=report,
                  differences=contrasts, gates=gates)
    if OUT.exists():
        run.prior.check(result == json.loads(OUT.read_bytes()), 'different summary')
    else:
        with OUT.open('x') as out:
            json.dump(result, out, indent=1, allow_nan=False)
    print('successful comparisons', [k for k, v in gates.items() if all(v.values())])


if __name__ == '__main__':
    main()
