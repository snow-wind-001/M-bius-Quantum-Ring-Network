"""E18 post-hoc exact receipt matching and common-price learning curves."""
from __future__ import annotations

from hashlib import sha256
import json
import zipfile

import numpy as np

from experiments.sound_human import (
    Batch, DATA, HISTORIES, OUT as MAIN, ROOT, Snapshot, Spending, allowance,
    blank, build, checked, features, film_prior, genre_mask, interval, moment,
    partitions, source, start_model, tails, teach,
)

PLAN = ROOT/'analysis/sound_human_match_plan.md'
LOCK = 'dcaf954bb614ba81a2781c02e14f3420bf46d4dd5abd448e8024cc89b9bf0b0c'
OUT = ROOT/'analysis/results/sound_human_match.json'
BILLS = tuple(range(8, 17))


def fixed_slot(limit: np.ndarray, tick: int) -> np.ndarray:
    """Buy slots 1,3,4 in the first 3-of-4 window. Later windows use regular spacing."""
    i, j = divmod(tick, 4)
    cost = (i+1)*limit//4-i*limit//4
    regular = (j+1)*cost//4 > j*cost//4
    return np.where((i == 0) & (cost == 3), j != 1, regular)


def simultaneous(losses: np.ndarray, which: int, weights: np.ndarray) -> dict:
    """Paired one-sided maxima with and without bootstrap dispersion scaling."""
    delta = losses-losses[:, which:which+1]
    mean = delta.mean(0)
    centered = weights @ delta-mean
    scale = centered.std(0, ddof=1)
    z = np.divide(centered, scale, where=scale > 1e-14, out=np.zeros_like(centered))
    maximum = float(np.quantile(z.max(1), .95))
    radius = float(np.quantile(centered.max(1), .95))
    report = dict(max_standardized=maximum, raw_radius=radius)
    for name, upper in [('standardized', mean+maximum*scale), ('raw', mean+radius)]:
        upper[which] = 0.
        grid = upper.reshape(len(HISTORIES), len(BILLS))
        minimum = [next((k for k, v in zip(BILLS, u) if v < .002), None) for u in grid]
        report[name] = dict(minimum=minimum, upper=grid.tolist())
    return report


def synchronized(batch: Batch, roots: dict[int, Snapshot], quota: np.ndarray,
                 x: np.ndarray, counts: np.ndarray, target: np.ndarray,
                 fixed: bool = False) -> tuple:
    """One causal teacher, no access to ratings. All readers see the same selected bits."""
    d = batch.data
    actor = start_model(d.n, x, counts, roots[24], 24, 'metric')
    actor.selector = Spending(quota, True)
    students = {k: start_model(d.n, x, counts, roots[k], k, 'pool') for k in HISTORIES}
    errors = {k: [] for k in HISTORIES}
    mask = []
    for j, r in enumerate(d.support.transpose(1, 0, 2)):
        f = r[:, 1]
        if fixed:
            ask = fixed_slot(quota, j)
        else:
            ask = actor.request(x[f], r[:, 3], target[f], 'sound')
            actor.settle(np.zeros(ask.sum()))
        mask.append(ask)
        # All commitments precede the single shared receipt.
        for s in students.values():
            chosen = s.request(x[f], r[:, 3], target[f], 'replay', ask)
            checked(np.array_equal(ask, chosen), 'different label sets')
        bits = (r[ask, 2] >= 5).astype(float)
        for k, s in students.items():
            s.settle(bits)
            if j%4 == 3:
                exam = d.test[:, j-3:j+1]
                movie = exam[:, :, 1]
                pred = s.predict(x[movie], exam[:, :, 3], target[movie])
                errors[k].append(((pred-(exam[:, :, 2] >= 5))**2).mean(1))
    mask = np.stack(mask, 1)
    checked(np.array_equal(mask.sum(1), quota), 'bill')
    return {k: d.by_person(np.mean(e, 0)) for k, e in errors.items()}, mask


def evaluate(batch: Batch, x: np.ndarray, counts: np.ndarray, base: np.ndarray,
             target: np.ndarray, main: dict) -> dict:
    n = len(batch.family)
    d = batch.data
    weights = np.random.default_rng(18725).multinomial(n, np.full(n, 1./n), size=5000)/n
    roots = {k: teach(d, k, x, base, counts) for k in HISTORIES}
    quota = allowance(roots[24].cov, blank(d.n, x, counts).prior[:-1], moment(x, counts))
    auto, original = synchronized(batch, roots, quota, x, counts, target)
    slot, control = synchronized(batch, roots, quota, x, counts, target, fixed=True)
    checked(np.array_equal(original.sum(0), main['h24_auto']['paid_by_slot']), 'primary positions')
    fixed13, _ = synchronized(batch, roots, np.full(d.n, 13), x, counts, target, fixed=True)
    bank = {}
    for k in BILLS:
        bank[k], _ = synchronized(batch, roots, np.full(d.n, k), x, counts, target)
    scores = np.stack([bank[k][h] for h in HISTORIES for k in BILLS], 1)
    for name, v in [('h24_auto', auto[24]), *((f'h{h}_k16', bank[16][h]) for h in HISTORIES)]:
        checked(np.allclose(interval(v, weights), main[name]['scores']['brier'],
                            atol=1.e-12, rtol=0.), 'reproducing original')
    arms = {'auto': auto[24], 'fixed_slot': slot[24], 'fixed13': fixed13[24],
            'active13': bank[13][24], 'fresh16': bank[16][0], 'old16': bank[16][24]}
    arms.update({f'same_h{k}': arr for k, arr in auto.items()})
    differences = {a+'-'+b: interval(arms[a]-arms[b], weights)
                   for a, b in [('auto', 'fixed_slot'), ('auto', 'fixed13'), ('auto', 'active13'),
                                ('fixed_slot', 'old16'), ('active13', 'old16'),
                                ('same_h0', 'fresh16'), ('same_h0', 'old16'),
                                ('auto', 'same_h0'), ('auto', 'same_h8'), ('auto', 'same_h16')]}
    return dict(people=n, paths=d.n, same_bill=int(quota.sum()), flat13_bill=d.n*13,
                fixed_slot_disagreement=int(np.sum(original != control)),
                means={k: interval(v, weights) for k, v in arms.items()}, contrasts=differences,
                bills=BILLS, grid=scores.mean(0).reshape(4, 9).tolist(),
                fresh=simultaneous(scores, 8, weights), full=simultaneous(scores, 35, weights))


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'matching plan')
    records, genres = source()
    old, dev, later = partitions(records)
    with zipfile.ZipFile(DATA) as archive:
        movies = archive.read('ml-1m/movies.dat').decode('latin1').splitlines()
    names = sorted(set(tag for r in movies for tag in r.split('::')[-1].split('|')))
    domains = genre_mask(genres, names)
    rows = tails(records, dev, later, domains)
    base, counts, x, _ = features(old, genres)
    target = film_prior(old, counts, 5)
    reference = json.loads(MAIN.read_text())
    report = dict(plan=LOCK, comparison_plan=reference['plan'])
    for name, multi in [('main', False), ('strict', True)]:
        batch = build(rows, domains, multi)
        result = evaluate(batch, x, counts, base, target, reference[name]['methods'])
        report[name] = result
        print(name, result['contrasts'], result['full']['standardized']['minimum'], flush=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
