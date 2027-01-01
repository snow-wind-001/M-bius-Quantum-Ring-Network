"""E19. Freeze all old-course behavior and intervene on new-skill priors only."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import pickle

import numpy as np

from experiments.shore_study import (
    DATA, DOMAINS, OUT as STUDY, ROOT, SEEDS, TEXT, Check, Student, continuation,
    digest, prefix, school, teach,
)

PLAN = ROOT/'analysis/shore_matched.md'
LOCK = '2f830cda4aeb16e692dc6c441d2291a6704d5a5ffa5de66232164fcfcf58d734'
OUT = DATA/'shore_matched.json'
ARMS = ('compose', 'local', 'single', 'shuffled')
BILLS = {'native': 512, 'each16': 64, 'pool80': 80}


def stable(row: dict) -> dict:
    """Remove only non-deterministic elapsed wall time."""
    if isinstance(row, list):
        return [stable(v) for v in row]
    if isinstance(row, dict):
        return {k: stable(v) for k, v in row.items() if k != 'ms'}
    return row


def by_word(p: Student, check: Check, seed: int, domain: str) -> dict:
    """Independent caps protect each new request from early depletion."""
    words, targets, _ = school(seed, domain)
    start = p.paid
    old, exams, records = [], [], []

    def audit():
        old.append(float(check.panel(p, words[:4], targets[:4]).mean()))
        exams.append([p.paid-start, float(check.panel(p, words[4:], targets[4:]).mean())])

    audit()
    for i in range(4, 8):
        records.append(teach(p, check, seed, i, words[i], targets[i], audit, budget=16))
    return dict(course=records, exam=exams, old=old)


def fork(parent: Student, check: Check, seed: int, domain: str, arm: str,
         policy: str, expected: dict | None = None) -> dict:
    if arm not in ARMS or policy not in BILLS:
        raise ValueError('Bad arm or budget')
    p = deepcopy(parent)
    p.mode = arm
    keys = {k: p.read(k) for k in p.names}
    if policy == 'each16':
        raw = by_word(p, check, seed, domain)
    else:
        raw = continuation(p, check, seed, 4, domain, None if policy == 'native' else 80)
    if expected is not None and stable(raw) != stable(expected):
        raise ArithmeticError('Original native run changed')
    entries = raw['course']
    audit, old = raw['exam'], raw['old']
    costs = [r['paid'] for r in entries]
    paid = p.paid-parent.paid
    if (p.pending is not None or p.moves-parent.moves != 512 or len(audit) != 17
            or sum(costs) != paid or paid > BILLS[policy] or len(old) != 17
            or audit[-1][0] != paid or len(entries) != 4):
        raise ArithmeticError('Incorrect charges')
    first = next((n for n, score in audit if score >= .8), None)
    margins = [b for r in entries for b in r['games']]
    if len(margins) != 16:
        raise ArithmeticError('Incomplete games')
    return dict(old_start=old[0], old_end=old[-1], drop=old[0]-min(old),
                drift=max(float(np.abs(p.read(k)-v).max()) for k, v in keys.items()),
                online=sum(r['correct'] for r in entries)/512,
                start=audit[0][1], end=audit[-1][1], prior=parent.paid, paid=paid,
                total=p.paid, unused=int(policy != 'native' and paid < BILLS[policy]),
                missed=int(first is None), n80=BILLS[policy]+1 if first is None else first,
                exact=sum(r['full'] for r in entries)/4,
                black=float((np.asarray(margins) > 0).mean()), costs=costs,
                declined=sum(r['declined'] for r in entries), margins=margins,
                old=old, exams=audit, traces=[r['trace'] for r in entries])


def stream(args: tuple) -> tuple:
    seed, prior, original = args
    check = Check(seed, json.loads(TEXT.read_text()))
    snapshots, prefix_rows = prefix(check, seed, 'compose')
    if stable(prefix_rows) != stable(prior):
        raise ArithmeticError('Prefix mismatch')
    student = snapshots[4]
    ref = pickle.dumps(student)
    results = {}
    for name in DOMAINS:
        results[name] = {}
        for bill in BILLS:
            data = {}
            for arm in ARMS:
                expected = original[name] if (arm, bill) == ('compose', 'native') else None
                data[arm] = fork(student, check, seed, name, arm, bill, expected)
                if pickle.dumps(student) != ref:
                    raise ArithmeticError('Modified original')
            results[name][bill] = data
    return seed, results


def summarize(rows: list) -> dict:
    n = len(rows)
    weights = np.random.default_rng(19304).multinomial(n, np.full(n, 1./n), size=10000)/n
    metrics = ('prior', 'paid', 'total', 'online', 'start', 'end', 'old_start', 'old_end',
               'drop', 'missed', 'unused', 'n80', 'exact', 'black', 'declined')
    values = {arm: {k: np.array([r[arm][k] for r in rows]) for k in metrics} for arm in ARMS}
    report = {}
    for arm, scores in values.items():
        entry = {k: float(v.mean()) for k, v in scores.items()}
        entry['missed_count'] = int(scores['missed'].sum())
        entry['unfilled_count'] = int(scores['unused'].sum())
        entry['min_paid'] = int(scores['paid'].min())
        entry['max_paid'] = int(scores['paid'].max())
        entry['max_drift'] = max(r[arm]['drift'] for r in rows)
        entry['worst_drop'] = float(scores['drop'].max())
        entry['per_word'] = np.mean([r[arm]['costs'] for r in rows], axis=0).tolist()
        if arm != 'compose':
            paired = {}
            for k, v in scores.items():
                delta = values['compose'][k]-v
                paired[k] = [float(delta.mean()), *np.quantile(weights @ delta, [.025, .975]).tolist()]
            entry['compose_minus'] = paired
        report[arm] = entry
    return report


def main() -> None:
    if sha256(PLAN.read_bytes().split(b'<!-- matched-results -->')[0]).hexdigest() != LOCK:
        raise ArithmeticError('Plan digest')
    raw = json.loads(STUDY.read_text())
    if digest(TEXT) != raw['text']:
        raise ArithmeticError('Feature digest')
    jobs = []
    for seed in SEEDS:
        row = raw['students'][str(seed)]
        jobs.append((seed, row['prefix']['compose'], {k: row['forks'][k]['compose_4'] for k in DOMAINS}))
    data = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, result in pool.map(stream, jobs):
            data[seed] = result
            if seed%4 == 0:
                print(seed, flush=True)
    memo = {k: {bill: summarize([r[k][bill] for r in data.values()]) for bill in BILLS}
            for k in DOMAINS}
    games = len(SEEDS)*16*len(ARMS)*len(BILLS)*len(DOMAINS)
    out = dict(plan=LOCK, archive=digest(STUDY), seeds=len(SEEDS), bootstrap=10000,
               games=games, replayed_native=len(SEEDS)*16*len(DOMAINS),
               new_games=games-len(SEEDS)*16*len(DOMAINS), summary=memo, rows=data)
    OUT.write_text(json.dumps(out, separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
