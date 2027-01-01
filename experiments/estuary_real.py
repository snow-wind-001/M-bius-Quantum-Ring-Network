"""E21. Adaptive payment with a shared receipt ledger on MovieLens 1M."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter
import zipfile

import numpy as np

from experiments.delta_real import (
    ARCHIVE, CACHE, DATA, ROOT, SOURCE, checked, course, era4, era5, features,
    genre_mask, interval, partitions, source, star_distribution,
)
from experiments.shore_human import blocks, path, tails
from mqr.studies.estuary_real import Filter, posterior, request, table

LOCK = '9d16f0d49531d3a757bd17ff2a9154a4a42ece8e0458b10cf686344dbee49a77'
PLAN = ROOT / 'analysis/estuary_real_plan.md'
OUT = ROOT / 'analysis/results/estuary_real.json'
TARIFFS = ((.05, .20, .50), (.10, .30, .70), (.20, .50, .80),
           (.40, .70, .90), (.55, .85, .95), (.70, .90, .98))


def unused20(u: np.ndarray) -> np.ndarray:
    """Exclude all complete E20 exams, revisits and simultaneous offers."""
    for _ in range(2):
        q = course(u)
        if len(q) >= 6:
            u = u[u[:, 3] > q[8 if len(q) == 9 else 5][-1, 3]]
        if len(q) < 9:
            break
    return u


def unused19(u: np.ndarray, domains: np.ndarray) -> np.ndarray:
    """Exclude earlier complete E18/E19 runs in the final time band."""
    last = -1
    for side in (None, 0, 1):
        p = path(u, domains, side)
        if len(p) == 14:
            last = max(last, p[-1][-1, 3])
    if last < 0:
        return u
    u = u[u[:, 3] > last]
    p = path(u, domains, None)
    if len(p) < 14:
        return u
    u = u[u[:, 3] > p[-1][-1, 3]]
    q = blocks(u)
    return u[u[:, 3] > q[-1][-1, 3]] if len(q) == 4 else u


def timeline(u: np.ndarray) -> list:
    checked(np.all(np.diff(u[:, 3]) >= 0), 'unsorted')
    out = []
    for size in (4, 2) * 3 + (2,) * 3:
        if len(u) < size:
            break
        out.append(u[:size])
        u = u[u[:, 3] > u[size - 1, 3]]
    return out


@dataclass
class Group:
    rows: list
    task: np.ndarray
    recall: np.ndarray
    coverage: list
    source: np.ndarray

    @property
    def n(self) -> int:
        return len(self.task)

    @property
    def bounds(self) -> tuple:
        return int(self.rows[0][:, 0, 3].min()), max(int(x[:, -1, 3].max()) for x in self.rows)

    @classmethod
    def make(cls, slices: list, seed: int, used: set) -> Group:
        accepted, cover = [], []
        for band, users in enumerate(slices):
            pieces = [timeline(u) for u in users]
            n = len(accepted)
            for group in pieces:
                if len(group) >= 6 and group[0][0, 0] not in used:
                    used.add(group[0][0, 0])
                    accepted.append((band, group))
            cover.append(dict(total=len(users), counts=[sum(len(x) >= j for x in pieces)
                          for j in range(1, 10)], admitted=len(accepted)-n))
        accepted.sort(key=lambda a: len(a[1]), reverse=True)
        rows = [np.stack([p[j] for _, p in accepted if j < 6 or len(p) == 9]) for j in range(9)]
        for left, right in zip(rows, rows[1:]):
            checked(np.all(left[:len(right), -1, 3] < right[:, 0, 3]), 'ties')
        for n, k in ((len(rows[0]), 6), (len(rows[-1]), 9)):
            batch = np.concatenate([v[:n] for v in rows[:k]], axis=1)
            checked(np.all(batch[:, :, 0] == batch[:, :1, 0]) and
                    np.all(np.diff(np.sort(batch[:, :, 1], axis=1), axis=1) > 0), 'mixed histories')
        rng = np.random.default_rng(seed)
        return cls(rows, rng.random((len(accepted), 3)).argsort(1),
                   rng.random((len(rows[-1]), 3)).argsort(1), cover,
                   np.array([b for b, _ in accepted]))


def prepare() -> tuple:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'plan changed')
    r, g = source()
    prior, fit, _ = partitions(r, 1000, 1700)
    _, fees, _ = partitions(r, 1700, 2400)
    _, d, l = partitions(r)
    with zipfile.ZipFile(DATA) as z:
        names = sorted(set(t for rec in z.read('ml-1m/movies.dat').decode('latin1').splitlines()
                           for t in rec.split('::')[-1].split('|')))
    domains = genre_mask(g, names)
    rows = tails(r, d, l, domains)
    groups = [[fit], [fees], [[unused20(era4(u)) for u in d]],
              [[unused20(era5(u, domains)) for u in l]] +
              [[unused19(u, domains) for a, u in rows if a == k] for k in (1, 2)]]
    cohorts = []
    # Deduplicate only the two evaluation cohorts. Assert development separation independently.
    used = set()
    for i, group in enumerate(groups):
        cohorts.append(Group.make(group, 21211+i, used if i >= 2 else set()))
    ids = np.r_[np.unique(prior[:, 0]), np.concatenate([c.rows[0][:, 0, 0] for c in cohorts])]
    checked(np.unique(ids).size == len(ids), 'participants overlap')
    prev = prior[:, 3].max()
    for c in cohorts:
        checked(prev < c.bounds[0], 'overlapping dates')
        prev = c.bounds[1]
    _, counts, x, _ = features(prior, g)
    pmf, n = star_distribution(prior, len(g))
    checked(np.array_equal(n, counts), 'inconsistent film counts')
    probes = np.random.default_rng(21046).choice(len(n), 16, p=n/n.sum())
    rates = np.stack([pmf[:, i:].sum(1) for i in (2, 3, 4)], 1)
    return cohorts, x, rates, probes, len(prior)


def evaluate(c: Group, probs: np.ndarray, rho: float, probes: np.ndarray, tariff: np.ndarray,
             policy: str = 'active', quote: np.ndarray | None = None, *,
             ring: bool = True, revisit: bool = False,
             previous: np.ndarray | None = None) -> dict:
    """Run independent students. Only queried support answers can change future state or fees."""
    source_probs = probs if quote is None else quote
    n, d = c.n, probs.shape[-1]
    gate = np.full((n, d), 1. / d)
    student = Filter(n, d, ring)
    if previous is not None:
        checked(previous.shape == student.state.shape and (previous >= 0.).all()
                and np.allclose(previous.sum(1), 1.), 'previous posterior')
        student.state[:] = previous
    scores, masks, errors, accuracy, recall = [], [], [], [], []
    saved, shift, elapsed = [], 0., 0.
    for j in range(3):
        t = c.task[:, j]
        rows = c.rows[2*j]
        start = perf_counter()
        student.begin(0. if policy == 'recent' and j == 1 else rho)
        if j == 0:
            entry = student.current()
        items = rows[:, :, 1]
        quote_table = source_probs[items, t[:, None]]
        if policy == 'blind_quote':
            gate.fill(1. / d)
        if policy == 'all' and not revisit:
            ask, score = np.ones(items.shape, bool), np.zeros(n)
        else:
            fixed = 4 if j == 0 or policy == 'all' else 4-j if policy == 'fixed' else 0
            ask, score = request(gate, source_probs[probes, t[:, None]], quote_table, tariff,
                                 'uniform' if policy in ('uniform', 'fixed') else 'active', fixed)
        masks.append(ask)
        scores.append(score)
        for i in range(4):
            paid = ask[:, i]
            target = rows[paid, i, 2] >= t[paid] + 3
            student.pay(probs[items[paid, i], t[paid]], target, paid)
            if j == 0 or (j == 1 and i == 0):
                checked(paid.all(), 'unpaid common evidence')
                gate = posterior(gate, quote_table[:, i], target)
        student.save(t)
        elapsed += perf_counter() - start
        if revisit:
            for old, p, prev in saved:
                shift = max(shift, float(abs((student.read(old)[:, None] * p).sum(2)-prev).max()))
        exam = c.rows[2*j+1]
        p = probs[exam[:, :, 1], t[:, None]]
        pred = (student.read(t)[:, None] * p).sum(2)
        y = exam[:, :, 2] >= t[:, None] + 3
        if j == 0:
            first = (((entry[:, None] * p).sum(2) - y)**2).mean(1)
        accuracy.append(((pred >= .5) == y).mean(1))
        errors.append(((pred-y)**2).mean(1))
        saved.append((t, p, pred))
    if revisit:
        for j, exam in enumerate(c.rows[6:]):
            t = c.recall[:, j]
            pred = (student.read(t)[:, None] * probs[exam[:, :, 1], t[:, None]]).sum(2)
            y = exam[:, :, 2] >= t[:, None] + 3
            recall.append(((pred-y)**2).mean(1))
    mask = np.stack(masks, axis=1)
    checked(student.paid == mask.sum() and shift < 1.e-12, 'billing or protected behavior')
    return dict(initial=first, history=student.current(), archive=student.memory,
                mask=mask, score=np.stack(scores, 1), brier=np.stack(errors, 1),
                accuracy=np.stack(accuracy, 1), bill=mask.sum(2),
                recall=np.stack(recall, 1) if revisit else None,
                stats=dict(paid=student.paid, step=student.distance/student.paid,
                           protected_drift=shift, persistent_bytes_per_user=(student.memory.nbytes+
                           student.state.nbytes+gate.nbytes)//n, update_and_request_ms=elapsed*1000/n))


def calibrate(groups: list, x: np.ndarray, rates: np.ndarray, probes: np.ndarray) -> tuple:
    fit, fee = groups[:2]
    grid = {}
    for a in (.4, .75, 1.15):
        for b in (0., .30, .6):
            p = table(x, rates, a, b)
            for rho in (0., .5, .8, 1.):
                grid[a, b, rho] = evaluate(fit, p, rho, probes, np.array([]), 'all')['brier'].mean()
    carry, reset = (min((k for k in grid if bool(k[2]) == share), key=grid.get)
                    for share in (True, False))
    p, blank = [table(x, rates, *param[:2]) for param in (carry, reset)]
    scores = evaluate(fit, p, carry[-1], probes, np.array([]))['score'][:, 1:]
    ref = evaluate(fee, blank, 0., probes, np.array([]), 'all')['brier'].mean(0)
    curves = []
    for spec in TARIFFS:
        cuts = np.quantile(scores, spec)
        run = evaluate(fee, p, carry[-1], probes, cuts)
        gap = run['brier'].mean(0) - ref
        curves.append(dict(cuts=cuts.tolist(), quantiles=spec, gap=gap.tolist(),
                           bill=run['bill'].mean(0).tolist(), passes=bool(gap[1:].max() <= .0005)))
    ok = [i for i, row in enumerate(curves) if row['passes']]
    pick = min(ok, key=lambda i: sum(curves[i]['bill'])) if ok else 0
    return (dict(carry=carry, reset=reset, pick=pick, fallback=not ok,
                 settings=[list(k)+[v] for k, v in grid.items()], curves=curves),
            p, blank, np.array(curves[pick]['cuts']))

FROZEN = ROOT / 'analysis/estuary_real_frozen.md'
FROZEN_SHA = 'f6f3aabfbec31e4d2c144c590537da2c0eb97408404d58f4238de56f78cba3c4'


def compare(c: Group, p: np.ndarray, reset: np.ndarray, plain: np.ndarray,
            rho: float, probes: np.ndarray, cuts: np.ndarray) -> dict:
    runs = {}
    for name in ('student', 'all_reset', 'same_reset', 'all_carry', 'uniform',
                 'fixed', 'recent', 'blind_quote', 'array', 'no_title'):
        empty = name.endswith('reset')
        probs = reset if empty else plain if name == 'no_title' else p
        mode = 'all' if name.startswith('all_') else (
            name if name in ('uniform', 'fixed', 'recent', 'blind_quote') else 'active')
        runs[name] = evaluate(c, probs, 0. if empty else rho, probes, cuts,
                              mode, quote=plain if name == 'no_title' else p,
                              ring=name != 'array', revisit=True)
    for name in ('same_reset', 'array', 'recent'):
        checked(np.array_equal(runs[name]['mask'], runs['student']['mask']), 'different purchases')
    checked(np.array_equal(runs['student']['bill'], runs['uniform']['bill']), 'different fee')
    for k in ('brier', 'recall'):
        checked(np.allclose(runs['student'][k], runs['array'][k], rtol=0., atol=1.e-12), 'coordinates')
    return runs


def roles(v: np.ndarray, task: np.ndarray) -> np.ndarray:
    """Restore the canonical 3/4/5 task order after per-person randomization."""
    return np.take_along_axis(v, task.argsort(1), axis=1)


def columns(z: np.ndarray, weights: np.ndarray) -> list:
    return [interval(x, weights) for x in z.T]


def report(groups: list, runs: list, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    t = np.concatenate([g.task for g in groups])
    rt = np.concatenate([g.recall for g in groups])
    n, m = len(t), len(rt)
    wt = rng.multinomial(n, np.ones(n)/n, 5000)/n
    wr = rng.multinomial(m, np.ones(m)/m, 5000)/m
    arm = {name: {k: np.concatenate([v[name][k] for v in runs])
                  for k in ('brier', 'accuracy', 'recall', 'bill', 'mask')} for name in runs[0]}
    learner = arm['student']
    delta, stats = {}, {}
    for name, v in arm.items():
        out = dict(paid=int(v['bill'].sum()),
                   pooled=interval(v['brier'][:, 1:].mean(1), wt),
                   brier=v['brier'].mean(0).tolist(), fees=v['bill'].mean(0).tolist(),
                   accuracy=v['accuracy'].mean(0).tolist(),
                   by_task=roles(v['brier'], t).mean(0).tolist(),
                   recall=roles(v['recall'], rt).mean(0).tolist(),
                   recall_pooled=interval(v['recall'].mean(1), wr))
        stats[name] = out
        if name == 'student':
            continue
        e = learner['brier'] - v['brier']
        r = learner['recall'] - v['recall']
        delta[name] = dict(pooled=interval(e[:, 1:].mean(1), wt), by_phase=columns(e, wt),
                           by_task=columns(roles(e, t), wt), recall=interval(r.mean(1), wr),
                           recall_task=columns(roles(r, rt), wr),
                           fee=interval((learner['bill']-v['bill']).sum(1), wt))
    bill = learner['bill']
    fee_changes = columns(np.diff(bill, axis=1), wt)
    switched = (learner['mask'] != arm['uniform']['mask']).any(2)[:, 1:]
    price = (bill != arm['blind_quote']['bill'])[:, 1:]
    # Task-conditioned diagnostics omit the common first course for sensitivity.
    later = {}
    for role in range(3):
        valid = (t[:, 0] != role)
        ix = np.where(valid)[0]
        wx = rng.multinomial(len(ix), np.ones(len(ix))/len(ix), 5000)/len(ix)
        def subset(z: np.ndarray) -> list:
            return interval(roles(z, t)[ix, role], wx)
        later[str(role+3)] = dict(n=len(ix), cost=subset(bill),
                                  brier=subset(learner['brier']),
                                  gaps={a: subset(learner['brier']-arm[a]['brier'])
                                        for a in ('same_reset', 'all_reset', 'uniform', 'all_carry')})
    gate = delta['all_reset']['pooled'][2] < .002 and delta['same_reset']['pooled'][2] < 0.
    return dict(n=n, m=m, averages=stats, paired=delta,
                fees=columns(bill, wt), fee_changes=fee_changes,
                counts_1to4=[np.bincount(x, minlength=5)[1:].tolist() for x in bill.T],
                strictly_decreasing=int((np.diff(bill, axis=1) < 0).all(1).sum()),
                pricing_changed=price.sum(0).tolist(), selection_changed=switched.sum(0).tolist(),
                later_by_task=later, later_pooled_pass=bool(gate),
                declining=all(v[2] < 0. for v in fee_changes),
                noninferior_to_all_carry=bool(delta['all_carry']['pooled'][2] < .002),
                improved_selection=bool(delta['uniform']['pooled'][2] < 0.))


def main() -> None:
    groups, x, rates, probes, prior = prepare()
    tune, p, reset, cuts = calibrate(groups, x, rates, probes)
    checked(sha256(FROZEN.read_bytes()).hexdigest() == FROZEN_SHA and
            tune['carry'] == (.75, 0., .5) and tune['reset'] == (.75, 0., 0.)
            and tune['pick'] == 2 and not tune['fallback'] and
            np.allclose(cuts, [.0002679499318837393, .000685417959505653, .0012425496692913733],
                        atol=1.e-11, rtol=0.), 'frozen design')
    checked([g.n for g in groups] == [639, 654, 397, 466] and
            [len(c.recall) for c in groups[2:]] == [193, 289], 'coverage')
    x = x.copy()
    x[:, -16:-8] = 0.
    plain = table(x, rates, *tune['carry'][:2])
    version = [compare(c, p, reset, plain, tune['carry'][-1], probes, cuts) for c in groups[2:]]
    result = dict(plan=LOCK, frozen=FROZEN_SHA, archive=ARCHIVE, source=SOURCE,
                  title=sha256(CACHE.read_bytes()).hexdigest(), development=tune,
                  coverage=[g.coverage for g in groups], calendar=[g.bounds for g in groups],
                  lookup_table_bytes=p.nbytes,
                  profiles=[{k: v['stats'] for k, v in runs.items()} for runs in version])
    for label, ix, seed in [('pooled', slice(None), 21114), ('earlier', slice(1), 21115),
                            ('later', slice(1, None), 21116)]:
        row = report(groups[2:][ix], version[ix], seed)
        print(label, row['fees'], row['later_pooled_pass'], row['declining'], flush=True)
        for ctrl in ('all_reset', 'same_reset', 'all_carry', 'uniform', 'blind_quote', 'fixed'):
            print(ctrl, row['paired'][ctrl]['pooled'])
        result[label] = row
    shared = prior + 18 * sum(g.n for g in groups[:2])
    pool = result['pooled']
    result['ledger'] = dict(public_ratings=prior, development_receipts=shared-prior,
                            shared=shared, assessment=6*(pool['n']+pool['m']),
                            total_with_shared={name: shared+v['paid']
                                               for name, v in pool['averages'].items()},
                            union_of_personal_all_arms=pool['n']*12)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
