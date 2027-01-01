"""Exploratory E46 constrained updates with one-sided 75% old-margin floors."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from analysis import strait46_guard_score as score

exam, run = score.exam, score.run
guard = run.guard
OUT = run.DATA/'strait46_guard_slack.json'
MODES = ('slack', 'preserve')
ARMS = tuple(f'{key}_{mode}' for key in ('id', 'public') for mode in MODES)
EXTRA = ('breach', 'floor', 'rounds', 'fallback', 'inexact', 'shrink', 'err', 'minimum')
FRACTION = .75
TOL = 1.e-10


def dual_projection(normals: np.ndarray, gap: np.ndarray, limit: int = 128) -> tuple:
    """Minimum-norm correction for N v + gap >= 0 by nonnegative dual coordinates."""
    if not len(gap) or gap.min() >= 0.:
        return np.zeros(normals.shape[1]), 0, 0.
    gram = normals@normals.T
    dual = np.zeros(len(gap))
    diag = gram.diagonal()
    if np.any((diag < 1.e-14) & (gap < -TOL)):
        return np.zeros(normals.shape[1]), 0, float(-gap.min())
    active = np.nonzero(diag >= 1.e-14)[0]
    for i in range(1, limit+1):
        for j in active:
            dual[j] = max(0., dual[j]-(gap[j]+gram[j]@dual)/diag[j])
        diff = gap+gram@dual
        # At a positive multiplier the row is tight. At zero, feasibility suffices.
        error = float(np.abs(np.where(dual > 0., diff, np.minimum(0., diff))).max())
        if error <= TOL:
            break
    return dual@normals, i, error


def step(mode: str, theta: np.ndarray, k: np.ndarray, residual: np.ndarray,
         a: np.ndarray, margins: np.ndarray) -> tuple[np.ndarray, dict]:
    """Use the protected incumbent as a feasible fallback after finite dual sweeps."""
    if mode not in MODES:
        raise ValueError('invalid one-sided update')
    raw = k.T@residual
    radius = np.linalg.norm(raw)
    surplus = a@theta-FRACTION*margins
    gap = surplus+a@raw
    projected = a-(a@k.T)@k if mode == 'preserve' else a
    corr, rounds, err = dual_projection(projected, gap)
    fallback = mode == 'preserve' and err > TOL
    if fallback:
        corr, more, err = dual_projection(a, gap)
        rounds += more
    direction = raw+corr
    norm = np.linalg.norm(direction)
    capped = norm > radius+TOL
    if norm > radius:
        direction *= radius/norm
    # A bounded solve can still miss a face. Any feasible segment begins at zero.
    change = a@direction
    bad = (surplus+change < -TOL) & (change < 0.)
    if bad.any():
        for _ in range(32):
            direction *= .5
            if np.all(surplus+a@direction >= -TOL):
                break
        else:
            direction[:] = 0.
    moved = k@direction
    if moved@moved > 2*(residual@moved):
        direction *= max(0., (residual@moved)/(moved@moved))
    if np.linalg.norm(direction) <= TOL:
        direction[:] = 0.
    values = a@(theta+direction)
    guard_ok = np.all(values >= FRACTION*margins-1.e-9) and np.all(values > 0.)
    actual = np.linalg.norm(residual-k@direction)
    run.prior.check(guard_ok and actual <= np.linalg.norm(residual)+1.e-12, 'unsafe step')
    stats = dict(norm=float(np.linalg.norm(direction)), raw=float(radius),
                 conflict=int((a@(theta+raw) <= 0.).sum()), active=len(a),
                 rank=-1, capped=int(capped), reversed=int((values <= 0.).sum()),
                 drift=float(np.max(np.abs(values-margins), initial=0.)), residual=float(actual))
    more = dict(breach=int((gap < -TOL).any()), floor=float(np.min(values/margins, initial=1.)),
                rounds=rounds, fallback=int(fallback), inexact=int(err > TOL),
                shrink=int(bad.any()), err=float(err),
                minimum=float(np.min(values-FRACTION*margins, initial=0.)))
    return direction, {**stats, **more}


class LatticeAnchors(guard.Anchors):
    """Canonical binary64 grid for bitwise ring/table agreement in finite dual sweeps."""

    @staticmethod
    def canonical(v):
        return np.ldexp(np.rint(np.ldexp(v, 43)), -43)

    def write(self, x: np.ndarray, z: np.ndarray, margin: float) -> None:
        quantized = self.canonical(margin)
        if margin > 1.e-7 and quantized <= 1.e-7:
            quantized += 2.**-43
        super().write(self.canonical(x), self.canonical(z), quantized)

    def rows(self) -> np.ndarray:
        return self.canonical(super().rows())


class OneSided(guard.Shared):
    """Same fresh estimator and archive as the primary study, different projection."""

    def __init__(self, policy: str, direct: bool = False):
        super().__init__('plain', direct)
        self.policy = policy
        self.anchors = LatticeAnchors(direct)

    def update(self, delta: np.ndarray, answer: int) -> dict:
        if not self.active or len(self.cards) >= 4 or answer not in (0, 1):
            raise ValueError('invalid paid comparison')
        z = (2*answer-1)*delta
        new = guard.condition(self.post, z)
        residual = new[:3]-new[3:]-self.k@self.theta
        a, margins = self.anchors.constraints()
        direction, values = step(self.policy, self.theta, self.k, residual, a, margins)
        self.theta += direction
        self.post = new
        self.cards.append(z)
        self._memory()
        return values


def replay(arm: str, lessons: list, direct: bool) -> tuple[dict, list]:
    access, mode = arm.split('_')
    model = OneSided(mode, direct)
    theta = np.zeros((73, 42))
    observed = np.zeros((72, len(run.STATS)))
    extra = np.zeros((72, len(EXTRA)))
    correct = np.zeros(72, bool)
    timing, keys, fees = [], [], []
    n = 0
    for i, (alias, explicit, offers) in enumerate(lessons):
        x = guard.key(alias, explicit, i+1 if access == 'id' else None)
        keys.append(x)
        model.begin(x)
        fees.append(len(offers))
        for delta, tie, answer in offers:
            start = perf_counter_ns()
            gap = delta@model.predict(x)
            choice = bool(tie if abs(gap) <= 1.e-12 else gap > 0.)
            after = perf_counter_ns()
            update = model.update(delta, answer)
            timing.append((after-start, perf_counter_ns()-after))
            correct[n] = choice == answer
            theta[n+1] = model.theta
            observed[n] = [update[field] for field in run.STATS]
            extra[n] = [update[field] for field in EXTRA]
            n += 1
        model.close()
    return dict(theta=theta, steps=observed, extra=extra, correct=correct,
                archived=model.anchors.rows(), x=np.array(keys),
                paid=np.array(fees), peak=np.array(model.peak)), timing


def train(sequences: list) -> tuple:
    raw, errors, clocks = {}, {}, {}
    for arm in ARMS:
        entries, times, maximum = [], [], {}
        for lessons in sequences:
            item, timing = replay(arm, lessons, False)
            direct, _ = replay(arm, lessons, True)
            for k, value in run.compare(item, direct).items():
                maximum[k] = max(value, maximum.get(k, 0.))
            entries.append(item)
            times.extend(timing)
        for k in entries[0]:
            raw[f'{arm}_{k}'] = np.stack([item[k] for item in entries])
        errors[arm] = maximum
        clocks[arm] = dict(median_ns=np.median(times, axis=0).tolist(),
                           p95_ns=np.percentile(times, 95, axis=0).tolist())
        print(arm, maximum, flush=True)
    return raw, errors, clocks


def extra_ledger(data: dict, arm: str) -> dict:
    mask = np.arange(72)[None, :] < data[arm+'_paid'].sum(1)[:, None]
    stats = dict(zip(EXTRA, data[arm+'_extra'][mask].T, strict=True))
    return dict(violating_proposal=int(stats['breach'].sum()),
                minimum_ratio=float(stats['floor'].min()),
                minimum_slack=float(stats['minimum'].min()),
                iterations=int(stats['rounds'].sum()),
                fallback=int(stats['fallback'].sum()),
                unresolved=int(stats['inexact'].sum()),
                shrunk=int(stats['shrink'].sum()),
                residual=float(stats['err'].max()))


def sources() -> dict:
    locked = json.loads(score.OUT.read_bytes())
    run.prior.check(locked['sources'] == score.sources(), 'changed primary analysis')
    files = [Path(__file__), score.OUT, run.ROOT/'analysis/strait46_guard_slack_plan.md']
    return {str(k.relative_to(run.ROOT)): run.digest(k) for k in files}


def main() -> None:
    locked = sources()
    raw, errors, clocks = train([run.receipts(seed) for seed in run.SEEDS])
    scripts = [run.prior.script(seed) for seed in run.SEEDS]
    cases = run.prior.grading_cases()['pair']
    users, boards = score.sampling_weights()
    effects, accounts, estimates, differences, gates = {}, {}, {}, {}, {}
    with np.load(exam.OUT.with_suffix('.npz'), allow_pickle=False) as archive:
        fees = archive['paid']
        for arm in ARMS:
            np.testing.assert_array_equal(fees, raw[arm+'_paid'])
            hits = np.stack([exam.grade(raw[arm+'_theta'][i], raw[arm+'_x'][i], fees[i],
                                        tasks, cases) for i, tasks in enumerate(scripts)])
            effects[arm] = score.draws(hits, fees, users, boards)
            estimates[arm] = score.interval(effects[arm])
            accounts[arm] = {**score.ledger(raw, arm, hits), **extra_ledger(raw, arm)}
            raw[arm] = hits
            print('graded', arm, flush=True)
        for access in ('id', 'public'):
            for other in ('plain', 'replay', 'lift'):
                ref = access+'_'+other
                effects[ref] = score.draws(archive[ref], fees, users, boards)
                run.prior.check(score.interval(effects[ref]) ==
                                json.loads(score.OUT.read_bytes())['estimates'][ref], 'changed gate')
            for candidate in MODES:
                left = access+'_'+candidate
                for other in ('plain', 'replay', 'lift', 'slack'):
                    if other == candidate:
                        continue
                    right = access+'_'+other
                    name = left+'_vs_'+other
                    differences[name] = score.interval({k: v-effects[right][k]
                                                        for k, v in effects[left].items()})
                    check = score.gate(differences[name], accounts[left])
                    check['verified'] = (accounts[left]['minimum_slack'] >= -1.e-9 and
                                         accounts[left]['violations'] == 0)
                    gates[name] = check
    run.prior.check(locked == sources(), 'source changed')
    run.save(OUT, dict(sources=locked, estimates=estimates, controls=errors, ledger=accounts,
                      extra=list(EXTRA), differences=differences, gates=gates), raw, clocks)
    print('successful comparisons', [k for k, v in gates.items() if all(v.values())])


if __name__ == '__main__':
    main()
