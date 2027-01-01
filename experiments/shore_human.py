"""E19 donor-learned transfer and same-price new tasks on real rating histories."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter
import zipfile

import numpy as np

from experiments.sound_human import (
    ARCHIVE, CACHE, DATA, ROOT, SOURCE, blank, features, genre_mask, interval, moment,
    partitions, path, source, tails,
)
from experiments.sound_human_later import subsequent
from mqr.studies.harbor_natural import checked
from mqr.studies.shore_human import (
    Ridge, Trials, columns, geometry, innovation, parts, pay, task,
)

PLAN = ROOT/'analysis/shore_human_plan.md'
LOCK = '199ff9d424ff6ea41a391f1082688aef8da1b6b50d21c035a1d13ca2ead46915'
OUT = ROOT/'analysis/results/shore_human.json'
FIT = ('fresh', 'bias', 'scalar', 'group', 'full')
KINDS = ('stars', 'pair')


def after_first(u: np.ndarray) -> np.ndarray:
    """Drop E13's first 16 source and later 16 target positions and all tied seconds."""
    if len(u) < 16:
        return u[:0]
    remaining = u[u[:, 3] > u[15, 3]]
    if len(remaining) < 16:
        return remaining[:0]
    return remaining[remaining[:, 3] > remaining[15, 3]]


def blocks(u: np.ndarray) -> list:
    """Strictly separated source, source exam, target and target exam."""
    checked((np.diff(u[:, 3]) >= 0).all(), 'record order')
    out = []
    for count in (24, 12, 32, 32):
        if len(u) < count:
            break
        piece = u[:count]
        out.append(piece)
        u = u[u[:, 3] > piece[-1, 3]]
    return out


@dataclass
class Group:
    rows: list
    orientation: np.ndarray
    available: list

    @property
    def n(self) -> int:
        return len(self.orientation)

    def ids(self) -> np.ndarray:
        return self.rows[0][:, 0, 0]

    def lessons(self, x: np.ndarray, votes: np.ndarray, kind: str) -> tuple:
        return (task(self.rows[0], x, votes, 'source'), task(self.rows[1], x, votes, 'source'),
                task(self.rows[2], x, votes, kind, self.orientation[:, :16]),
                task(self.rows[3], x, votes, kind, self.orientation[:, 16:]))


def organize(users: list, seed: int) -> Group:
    kept = []
    progress = np.zeros(4, dtype=int)
    for u in users:
        group = blocks(u)
        progress[:len(group)] += 1
        if len(group) == 4:
            kept.append(group)
    rows = [np.stack(t) for t in zip(*kept)]
    movies = np.concatenate(rows, axis=1)[:, :, 1]
    checked((np.diff(np.sort(movies, axis=1), axis=1) > 0).all(), 'repeated film')
    for a, b in zip(rows, rows[1:]):
        checked((a[:, -1, 3] < b[:, 0, 3]).all(), 'block separation')
    orientation = np.random.default_rng(seed).random((len(kept), 32)) < .5
    return Group(rows, orientation, progress.tolist())


def groups(records: np.ndarray, genres: np.ndarray) -> tuple:
    prior, donors, _ = partitions(records, 1000, 2400)
    old, dev, late = partitions(records)
    with zipfile.ZipFile(DATA) as archive:
        movies = archive.read('ml-1m/movies.dat').decode('latin1').splitlines()
    names = sorted(set(tag for r in movies for tag in r.split('::')[-1].split('|')))
    domains = genre_mask(genres, names)
    residual = subsequent(tails(records, dev, late, domains), domains)
    final = []
    for _, u in residual:
        steps = path(u, domains, None)
        if len(steps) == 14:
            final.append(u[u[:, 3] > steps[-1][-1, 3]])
    training = organize(donors, 19131)
    main = organize([after_first(u) for u in dev], 19132)
    later = organize(final, 19133)
    checked((training.n, main.n, later.n) == (627, 535, 49), 'coverage')
    checked(prior[:, 3].max() < training.rows[0][:, :, 3].min() and
            training.rows[-1][:, :, 3].max() < main.rows[0][:, :, 3].min() and
            main.rows[-1][:, :, 3].max() < later.rows[0][:, :, 3].min(), 'calendar')
    exclusive = ~np.isin(later.ids(), np.r_[np.unique(old[:, 0]), main.ids()])
    return prior, training, main, later, exclusive


def star_distribution(old: np.ndarray, size: int) -> tuple:
    """Five smoothed probabilities per movie, estimated exclusively before the donor era."""
    histogram = np.zeros((size, 5))
    np.add.at(histogram, (old[:, 1], old[:, 2]-1), 1.)
    n = histogram.sum(1)
    hist = histogram.sum(0)/len(old)
    return (histogram+10.*hist)/(n[:, None]+10.), n


def old_skill(source_rows: Trials, x: np.ndarray, counts: np.ndarray) -> tuple:
    source_model = blank(len(source_rows.bit), x, counts)
    for j in range(24):
        pay(source_model, source_rows, j)
    mean = source_model.live.copy()
    mean.flags.writeable = False
    return mean, source_model


def train(group: Group, x: np.ndarray, counts: np.ndarray, votes: np.ndarray, kind: str) -> dict:
    """Use only historical donors. The held-out examination cohorts never enter this fit."""
    a, _, b, exam = group.lessons(x, votes, kind)
    old, _ = old_skill(a, x, counts)
    source_scores = parts(exam.x, old)
    target = blank(group.n, x, counts)
    models = {}
    for j in range(17):
        if j:
            pay(target, b, j-1)
        factors = innovation(target, exam)
        for arm in FIT:
            design = columns(source_scores, factors, arm)
            if arm not in models:
                models[arm] = Ridge(design.shape[2])
            models[arm].add(design, exam.bit-exam.base, 17)
    return {k: m.fit() for k, m in models.items()}


def evaluate(group: Group, x: np.ndarray, counts: np.ndarray, votes: np.ndarray,
             kind: str, coef: dict) -> tuple:
    """One signed transfer map for all prices. Neither source nor target exams update it."""
    a, review, b, exam = group.lessons(x, votes, kind)
    old, bank = old_skill(a, x, counts)
    reference = bank.predict(review.x, review.time, review.base, old=True)
    held = parts(exam.x, old)
    target = blank(group.n, x, counts)
    carry = blank(group.n, x, counts)
    var = carry.prior[:-1]
    prior = np.linalg.inv(np.diag(1./var)+24*moment(x, counts))
    carry.cov[:, :-1, :-1] = .5*(np.diag(var)+prior)
    carry.live[:] = carry.mean[:, :-1] = old*2**-.5
    vector = {}
    scores = {k: [] for k in (*FIT, 'cut', 'zero', 'raw', 'carry')}
    movement = 0.
    learn = 0.
    checks = 0
    for j in range(17):
        if j:
            start = perf_counter()
            movement += pay(target, b, j-1)
            learn += perf_counter()-start
            pay(carry, b, j-1)
            if j == 1:
                angle, ratio = geometry(target.mean, coef['full'], old)
                vector.update(angle=angle, ratio=ratio)
            past = bank.predict(review.x, review.time, review.base, old=True)
            checked(np.array_equal(reference, past), 'recalled behavior moved')
            checks += past.size
        current = innovation(target, exam)
        for name in FIT:
            design = columns(held, current, name)
            pred = exam.base + design @ coef[name]
            scores[name].append(pred.clip(0., 1.))
        width = current.shape[2]
        # Same trained weights, but remove only the effect of old feedback on the gain.
        scores['cut'].append((exam.base+design[:, :, :-width] @ coef['full'][:-width]).clip(0., 1.))
        no_old = columns(np.zeros_like(held), current, 'full')
        scores['zero'].append((exam.base+no_old @ coef['full']).clip(0., 1.))
        for name, model in [('raw', target), ('carry', carry)]:
            scores[name].append(model.predict(exam.x, exam.time, exam.base))
    probability = {k: np.stack(v, 1) for k, v in scores.items()}
    losses = {k: ((v-exam.bit[:, None])**2).mean(2) for k, v in probability.items()}
    objective = dict(old_brier=float(((reference-review.bit)**2).mean()), checks=checks,
                     old_bytes=old[0].nbytes, target_bytes=target.nbytes(),
                     shadow_step_norm=movement, updates=16*group.n, update_ms=1000*learn,
                     positive=float(exam.bit.mean()), trim_cost=int(group.n*24),
                     accuracy={k: float(((v[:, -1] >= .5) == exam.bit).mean())
                               for k, v in probability.items()})
    return losses, vector, objective


def frontier(losses: dict, anchor: str, weights: np.ndarray) -> dict:
    """Upper bounds simultaneous over all listed arms and 17 nested receipt prices."""
    values = np.concatenate(list(losses.values()), 1)
    diff = values-losses[anchor][:, -1:]
    mu = diff.mean(0)
    centered = weights @ diff-mu
    sd = centered.std(0, ddof=1)
    z = np.divide(centered, sd, out=np.zeros_like(centered), where=sd > 1.e-14)
    quantile = float(np.quantile(z.max(1), .95))
    upper = (mu+quantile*sd).reshape(-1, 17)
    return dict(scale=quantile,
                upper={name: a.tolist() for name, a in zip(losses, upper)},
                minimum={name: next((j for j, u in enumerate(a) if u < .002), None)
                         for name, a in zip(losses, upper)})


def report(losses: dict, metrics: dict) -> dict:
    n = len(losses['full'])
    weights = np.random.default_rng(19138).multinomial(n, np.full(n, 1./n), size=5000)/n
    paired = {}
    for name, other in losses.items():
        if name == 'full':
            continue
        delta = losses['full']-other
        paired[name] = dict(mean=interval(delta.mean(1), weights),
                            initial=interval(delta[:, 0], weights),
                            final=interval(delta[:, -1], weights))
    return dict(users=n, full=frontier(losses, 'full', weights),
                fresh=frontier(losses, 'fresh', weights),
                metrics={k: interval(v, weights) for k, v in metrics.items()},
                brier={k: v.mean(0).tolist() for k, v in losses.items()}, pairs=paired)


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'fixed protocol')
    records, genres = source()
    early, donors, primary, later, exclusive = groups(records, genres)
    _, counts, x, plain = features(early, genres)
    votes, n = star_distribution(early, len(genres))
    checked(np.array_equal(n, counts), 'film totals')
    out = dict(source=SOURCE, archive=ARCHIVE, title=sha256(CACHE.read_bytes()).hexdigest(),
               protocol=LOCK, prior_records=len(early), shared=386655, bootstrap=5000,
               coverage=[z.available for z in (donors, primary, later)],
               exclusive=int(exclusive.sum()))
    for kind in KINDS:
        coef = train(donors, x, counts, votes, kind)
        small = train(donors, plain, counts, votes, kind)
        row = dict(coefficients={k: v.tolist() for k, v in coef.items()})
        for name, cohort in [('main', primary), ('later', later)]:
            losses, metrics, facts = evaluate(cohort, x, counts, votes, kind, coef)
            losses['no_title'] = evaluate(cohort, plain, counts, votes, kind, small)[0]['full']
            row[name] = report(losses, metrics)
            row[name]['details'] = facts
            if name == 'later' and exclusive.any():
                row['exclusive'] = report({k: v[exclusive] for k, v in losses.items()},
                                          {k: v[exclusive] for k, v in metrics.items()})
            print(kind, name, row[name]['full']['minimum'], row[name]['pairs']['fresh'], flush=True)
        out[kind] = row
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
