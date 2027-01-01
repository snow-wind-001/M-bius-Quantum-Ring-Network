"""E18. New chronological windows of historical one-bit requests. Aggregate output only."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter
import zipfile

import numpy as np

from experiments.keel_human_later import continuation, staggered
from experiments.sail_human import (
    ARCHIVE, BUDGETS, CACHE, DATA, HISTORIES, ROOT, SOURCE, Cohort, Snapshot,
    blank, bounds, checked, features, film_prior, genre_mask, interval,
    old_scores, partitions, source, teach, trajectory,
)
from mqr.studies.keel_human import Selector

PLAN = ROOT/'analysis/sound_human_plan.md'
LOCK = '6663130490329ef0fb898e354f3f841def6519d8342b797a3cc0d725be14ffdc'
OUT = ROOT/'analysis/results/sound_human.json'
FAMILIES = ('early', 'dev', 'late')


def late_tail(u: np.ndarray, domains: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Discard every complete E16/E17 time prefix. Respect E16's generator order."""
    _, prior = continuation(u, 14)
    if len(prior) != 14:
        return u[:0]
    order = sum(([5, 7] if i else [7, 5] for i in rng.integers(2, size=4)), [])
    _, tests = staggered(u, prior[-1][-1, 3], order)
    if len(tests) < 8:
        return u[:0]
    last = tests[-1][-1, 3]
    for side in (0, 1):
        p = trajectory(u, domains, side)
        if len(p) == 4:
            last = max(last, p[-1][-1, 3])
    return u[u[:, 3] > last]


def tails(r: np.ndarray, dev: list, later: list, domains: np.ndarray) -> list:
    """Future slices of previous cohorts. Do not carry personal parameters forward."""
    t1 = min(v[0, 3] for v in dev)
    t2 = min(v[0, 3] for v in later)
    ordered = r[np.lexsort((r[:, 1], r[:, 3], r[:, 0]))]
    people = np.split(ordered, np.flatnonzero(np.diff(ordered[:, 0]))+1)
    rows = [(int(u[0, 3] >= t1), u[u[:, 3] >= t2]) for u in people if u[0, 3] < t2]
    rng = np.random.default_rng(16166)
    rows += [(2, late_tail(u, domains, rng)) for u in later]
    checked(len(rows) == 6040 and all((u[:, 3] >= t2).all() for _, u in rows), 'tail split')
    return rows


def path(u: np.ndarray, domains: np.ndarray, start: int | None) -> list:
    """Three 8+4 old rounds then four 4+4 new rounds. Skip ties between roles."""
    checked(start in (0, 1, None) and (np.diff(u[:, 3]) >= 0).all(), 'chronology')
    parts = []
    last = -1
    for i, count in enumerate([8, 4]*3+[4, 4]*4):
        tail = u[u[:, 3] > last]
        if start is not None:
            category = start if i < 6 else 1-start
            tail = tail[domains[tail[:, 1]] == category]
        if len(tail) < count:
            break
        parts.append(tail[:count])
        last = tail[count-1, 3]
    return parts


@dataclass
class Batch:
    data: Cohort
    family: np.ndarray
    availability: list


def build(rows: list, domains: np.ndarray, multi: bool) -> Batch:
    """Assemble common support and common held-out exam rows across histories."""
    slots = (0, 1) if multi else (None,)
    progress = np.zeros((len(slots), 7), int)
    paths = []
    for uid, (family, u) in enumerate(rows):
        for j, side in enumerate(slots):
            pieces = path(u, domains, side)
            progress[j, :len(pieces)//2] += 1
            if len(pieces) == 14:
                paths.append((uid, family, j, *pieces))
    numbers, original, starts, *sets = [np.stack(z) for z in zip(*paths)]
    _, first, group = np.unique(numbers, return_index=True, return_inverse=True)
    all_rows = np.concatenate(sets, 1)
    checked((np.diff(np.sort(all_rows[:, :, 1], axis=1), axis=1) > 0).all(), 'repeated title')
    data = Cohort(np.concatenate(sets[:6:2], 1), np.concatenate(sets[1:6:2], 1),
                  np.concatenate(sets[6::2], 1), np.concatenate(sets[7::2], 1), group, starts)
    for a, b in zip(sets, sets[1:]):
        checked((a[:, -1, 3] < b[:, 0, 3]).all(), 'exposure boundaries')
    return Batch(data, original[first], progress.tolist())


def moment(x: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Early-cohort exposure moment. Includes neither individual nor future catalog use."""
    return x.T @ (x*(counts/counts.sum())[:, None])


def allowance(s: np.ndarray, prior: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Integer quota per path from [n,d,d] old posteriors and a frozen moment."""
    ratio = np.einsum('nij,ji->n', s, m)/np.dot(np.diag(m), prior)
    checked((ratio >= -1e-10).all() and (ratio <= 1.+1e-10).all(), 'old uncertainty')
    return np.ceil(16*np.sqrt(ratio.clip(0., 1.))).astype(int)


class Spending(Selector):
    """Ready before teacher feedback. Four announced rounds of four opportunities."""
    def __init__(self, quota: np.ndarray, active: bool):
        checked(quota.ndim == 1 and quota.dtype.kind in 'iu' and
                ((0 <= quota) & (quota <= 16)).all(), 'quota')
        super().__init__(len(quota))
        self.limit = quota.astype(int, copy=True)
        self.used = np.zeros_like(self.limit)
        self.active = active

    def choose(self, gain: np.ndarray, ratio: np.ndarray, policy: str,
               override: np.ndarray | None) -> np.ndarray:
        checked(policy == 'sound' and override is None and self.tick < 16, 'acquisition')
        i, j = divmod(self.tick, 4)
        end = (i+1)*self.limit//4
        start = i*self.limit//4
        cost = end-start
        if self.active:
            left = end-self.used
            ask = (left > 0) & ((left == 4-j) | (gain >= self.ring.average()))
        else:
            ask = (j+1)*cost//4 > j*cost//4
        self.used += ask
        self.ring.push(gain)
        self.tick += 1
        checked((self.used <= end).all() and (j != 3 or np.array_equal(self.used, end)),
                'per-round mismatch')
        return ask


def start_model(n: int, x: np.ndarray, counts: np.ndarray, old: Snapshot,
                h: int, how: str):
    """Target always starts with a fresh clock and zero short-term bias."""
    student = blank(n, x, counts)
    if h and how != 'reset':
        if how == 'personal':
            old.initialize(student, 2**-.5, .5)
        else:
            base = student.prior[:-1]
            pooled = np.linalg.inv(np.diag(1./base)+h*moment(x, counts))
            student.cov[:, :-1, :-1] = (np.diag(base)+pooled)/2
            if how == 'mean':
                student.cov[:, :-1, :-1] = np.diag(base)
            if how != 'metric':
                student.mean[:, :-1] = student.live[:] = old.mean*2**-.5
    return student


def replay(batch: Batch, snap: Snapshot, h: int, quota: np.ndarray,
           x: np.ndarray, counts: np.ndarray, base: np.ndarray, target: np.ndarray,
           active: bool = True, how: str = 'pool', dry: bool = False) -> tuple:
    """Reveal one binary answer per receipt. Exams are evaluated only after a round."""
    data = batch.data
    start = perf_counter()
    s = start_model(data.n, x, counts, snap, h, how)
    s.selector = Spending(quota, active)
    reference = old_scores(snap.mean, data, x, base)
    frozen = snap.mean.copy()
    frozen.flags.writeable = False
    old_loss = ((reference-(data.revisit[:, :, 2] >= 4))**2).mean(1)
    take, loss, acc = [], [], []
    checks = moved = 0
    drift = path_norm = forecast_s = learn_s = 0.
    for j, r in enumerate(data.support.transpose(1, 0, 2)):
        f = r[:, 1]
        tic = perf_counter()
        ask = s.request(x[f], r[:, 3], target[f], 'sound')
        y = np.zeros(ask.sum()) if dry else (r[ask, 2] >= 5).astype(float)
        stats = s.settle(y)
        learn_s += perf_counter()-tic
        take.append(ask)
        if dry:
            continue
        moved += stats['moved']
        path_norm += stats['online_norm']
        if h and np.any(ask):
            delta = np.abs(old_scores(frozen, data, x, base)[ask]-reference[ask])
            checks += delta.size
            drift = max(drift, float(delta.max()))
        if j%4 != 3:
            continue
        exam = data.test[:, j-3:j+1]
        i = exam[:, :, 1]
        tic = perf_counter()
        p = s.predict(x[i], exam[:, :, 3], target[i])
        forecast_s += perf_counter()-tic
        truth = exam[:, :, 2] >= 5
        loss.append(((p-truth)**2).mean(1))
        acc.append(((p >= .5) == truth).mean(1))
    decisions = np.stack(take, 1)
    checked(np.array_equal(decisions.sum(1), quota), 'charges')
    if dry:
        return decisions, {}, {}
    checked(drift == 0 and checks == (int(quota.sum())*12 if h else 0), 'retention')
    by_round = np.stack(loss, 1)
    vectors = dict(brier=data.by_person(by_round.mean(1)), accuracy=data.by_person(np.mean(acc, 0)),
                   charged=data.by_person(quota), revisit=data.by_person(old_loss))
    stats = dict(old=h, old_paid=h*data.n, new_paid=int(quota.sum()),
                 total=h*data.n+int(quota.sum()), active=active,
                 bill_hist=np.bincount(quota, minlength=17).tolist(),
                 paid_by_slot=decisions.sum(0).tolist(), checks=checks, max_drift=drift,
                 brier_by_round=[float(data.by_person(row).mean()) for row in loss],
                 committed_steps=moved, norm=path_norm,
                 new_bytes=s.nbytes()+16, retained_bytes=frozen[0].nbytes if h else 0,
                 study_s=perf_counter()-start, learn_ms=1000*learn_s, forecast_ms=1000*forecast_s)
    return decisions, vectors, stats


def evaluate(batch: Batch, x: np.ndarray, plain: np.ndarray, counts: np.ndarray,
             base: np.ndarray, target: np.ndarray) -> dict:
    data, family = batch.data, batch.family
    n = len(family)
    weights = np.random.default_rng(18725).multinomial(n, np.full(n, 1./n), size=5000)/n
    summaries, vals, contrasts = {}, {}, {}
    trial = blank(data.n, x, counts)
    m = moment(x, counts)
    hist = {}
    design = []
    for h in HISTORIES:
        snap = teach(data, h, x, base, counts)
        auto = allowance(snap.cov, trial.prior[:-1], m)
        hist[h] = auto
        for k in BUDGETS:
            design.append((f'h{h}_k{k}', snap, h, np.full(data.n, k), x, False, 'pool'))
        design += [(f'h{h}_auto', snap, h, auto, x, True, 'pool'),
                   (f'h{h}_even', snap, h, auto, x, False, 'pool')]
    for name in ('personal', 'mean', 'metric', 'reset', 'no_title'):
        a = plain if name == 'no_title' else x
        special = teach(data, 24, a, base, counts) if name == 'no_title' else snap
        design.append((name, special, 24, hist[24], a, True, name))
    masks = {}
    for name, root, h, limit, inputs, active, how in design:
        parts = batch, root, h, limit, inputs, counts, base, target, active, how
        dry = replay(*parts, dry=True)[0]
        actual, v, sm = replay(*parts)
        checked(np.array_equal(actual, dry), 'purchase used outcome')
        vals[name] = v
        sm['scores'] = {k: interval(u, weights) for k, u in v.items()}
        sm['families'] = {label: {k: float(u[family == i].mean()) for k, u in v.items()}
                          for i, label in enumerate(FAMILIES) if np.any(family == i)}
        summaries[name] = sm
        masks[name] = actual
    contrast_pairs = [('h24_auto', name) for name in
                      ('h0_k16', 'h24_k16', 'h24_even', 'h24_k12', 'h24_k8',
                       'personal', 'mean', 'metric', 'reset', 'no_title')]
    contrast_pairs += [(f'h{h}_auto', f'h{prev}_auto')
                       for h, prev in zip(HISTORIES[1:], HISTORIES)]
    for name, other in contrast_pairs:
        key = name+'-'+other
        contrasts[key] = {k: interval(vals[name][k]-vals[other][k], weights)
                          for k in ('brier', 'charged', 'accuracy')}
        contrasts[key]['question_disagreements'] = int((masks[name] != masks[other]).sum())
    grid = np.stack([vals[f'h{h}_k{k}']['brier'] for h in HISTORIES for k in BUDGETS], 1)
    decreasing = np.diff(np.stack(list(hist.values())), axis=0)
    checked((decreasing <= 0).all(), 'monotonic acquisition')
    return dict(people=n, paths=data.n, people_by_family=np.bincount(family, minlength=3).tolist(),
                available=batch.availability, strict_drop=(decreasing < 0).sum(1).tolist(),
                auto_old_to_new=contrasts, methods=summaries,
                grid=grid.mean(0).reshape(4, 5).tolist(),
                fresh=bounds(grid, 4, weights), full=bounds(grid, 19, weights))


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'plan')
    records, genres = source()
    old, dev, later = partitions(records)
    with zipfile.ZipFile(DATA) as archive:
        movies = archive.read('ml-1m/movies.dat').decode('latin1').splitlines()
    names = sorted(set(tag for r in movies for tag in r.split('::')[-1].split('|')))
    domains = genre_mask(genres, names)
    tails_by_user = tails(records, dev, later, domains)
    base, counts, x, plain = features(old, genres)
    target = film_prior(old, counts, 5)
    output = dict(plan=LOCK, data=ARCHIVE, source=SOURCE,
                  frozen_title=sha256(CACHE.read_bytes()).hexdigest(),
                  shared=len(old)+31961, bootstrap=5000)
    for label, multi in [('main', False), ('strict', True)]:
        cohort = build(tails_by_user, domains, multi)
        result = evaluate(cohort, x, plain, counts, base, target)
        output[label] = result
        print(label, result['people'], result['paths'],
              result['auto_old_to_new']['h24_auto-h0_k16'], flush=True)
    OUT.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
