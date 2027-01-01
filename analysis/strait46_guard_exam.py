"""Score committed parameter snapshots on E45's untouched-by-learning online boards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import strait46_guard as run

OUT = run.DATA/'strait46_guard_exam.json'
THRESHOLD = 34560
TASKS = 18
MAXSTEP = 4*TASKS


def verify_inputs() -> dict:
    """Check the training commit and E45 exam fingerprints before grading."""
    training = json.loads(run.OUT.read_bytes())
    run.prior.check(training['sources'] == run.inputs(), 'stale learner')
    archive = run.OUT.with_suffix('.npz')
    run.prior.check(training['arrays'] == run.digest(archive), 'stale weights')
    files = [run.OUT, archive, Path(__file__), run.prior.MAPS,
             run.prior.MAPS.with_suffix('.json'), run.DATA/'soundings45_online.json',
             run.ROOT/'analysis/strait41_audit.py']
    return {str(f.relative_to(run.ROOT)): run.digest(f) for f in files}


def hit_counts(weights: np.ndarray, contrasts: np.ndarray, right_on_tie: np.ndarray,
               teacher: np.ndarray) -> np.ndarray:
    """Use E45's physical tie rule, returning counts [times,120 openings]."""
    limits = np.where(right_on_tie, np.nextafter(-1.e-12, -np.inf), 1.e-12)
    values = np.empty((len(weights), 120), dtype=np.uint16)
    for i in range(0, len(weights), 32):
        batch = weights[i:i+32]
        choice = batch @ contrasts.T > limits
        correct = (choice == teacher).reshape(len(batch), 120, 360)
        values[i:i+len(batch)] = correct.sum(-1)
    return values


def collisions(tasks: list, labels: dict) -> list:
    """Exact impossibility witnesses for requests sharing a key but opposing signs."""
    pairs = []
    for i, (target, alias, axis, cue, sign) in enumerate(tasks):
        for j, other in enumerate(tasks[:i]):
            if other != (target, alias, axis, cue, -sign):
                continue
            ties = int((labels[1][target] == labels[-1][target]).sum())
            run.prior.check(43200+ties < 2*THRESHOLD, 'simultaneous threshold possible')
            pairs.append([j, i, ties])
    return pairs


def grade(theta: np.ndarray, x: np.ndarray, fees: np.ndarray, tasks: list,
          cases: tuple) -> np.ndarray:
    """Recompute every old response after every later paid step without archived W."""
    truth, right, contrasts = cases
    n = int(fees.sum())
    hits = np.zeros((TASKS, MAXSTEP+1, 120), dtype=np.uint16)
    start = 0
    coefs = theta[:n+1].reshape(-1, 3, run.guard.WIDTH)
    for i, (target, _, axis, cue, sign) in enumerate(tasks):
        w = coefs[start:] @ x[i]
        hits[i, start:n+1] = hit_counts(w, contrasts[axis, cue], right, truth[sign][target])
        start += fees[i]
    return hits


def main() -> None:
    sources = verify_inputs()
    cases = run.prior.grading_cases()['pair']
    scripts = [run.prior.script(seed) for seed in run.SEEDS]
    pairs = [collisions(script, cases[0]) for script in scripts]
    results = {}
    with np.load(run.OUT.with_suffix('.npz'), allow_pickle=False) as data:
        results['paid'] = data['id_plain_paid']
        for arm in run.ARMS:
            states, keys = data[arm+'_theta'], data[arm+'_x']
            items = []
            for i, script in enumerate(scripts):
                hits = grade(states[i], keys[i], results['paid'][i], script, cases)
                if arm.startswith('public'):
                    for earlier, later, ties in pairs[i]:
                        start = results['paid'][i, :later].sum()
                        end = results['paid'][i].sum()
                        same = slice(start, end+1)
                        combined = (hits[earlier, same]+hits[later, same]).sum(-1)
                        run.prior.check(np.all(np.abs(combined.astype(int)-43200) <= ties),
                                        'same-key contradiction')
                items.append(hits)
            results[arm] = np.stack(items)
            print(arm, flush=True)
    run.prior.check(sources == verify_inputs(), 'sources changed')
    run.save(OUT, dict(sources=sources, conflicts=pairs), results)


if __name__ == '__main__':
    main()
