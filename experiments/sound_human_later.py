"""E18. Evaluate the simplified schedule in subsequent disjoint time windows."""
from __future__ import annotations

from hashlib import sha256
import json
import zipfile

import numpy as np

from experiments.sound_human import (
    DATA, HISTORIES, ROOT, allowance, blank, build, checked, features, film_prior, genre_mask,
    interval, moment, partitions, path, replay, source, tails, teach,
)
from experiments.sound_human_match import synchronized

PLAN = ROOT/'analysis/sound_human_later_plan.md'
LOCK = '69707e6aedc29db874474605997c6b98752e54e0832d78ab32931410fe2d7128'
OUT = ROOT/'analysis/results/sound_human_later.json'


def subsequent(rows: list, domains: np.ndarray) -> list:
    """Drop every used primary and crossed path, including ties at the maximum date."""
    rest = []
    for family, u in rows:
        original = path(u, domains, None)
        if len(original) != 14:
            continue
        last = original[-1][-1, 3]
        for k in (0, 1):
            launched = path(u, domains, k)
            if len(launched) == 14:
                last = max(last, launched[-1][-1, 3])
        rest.append((family, u[u[:, 3] > last]))
    return rest


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'time validation plan')
    r, genres = source()
    old, dev, later = partitions(r)
    with zipfile.ZipFile(DATA) as archive:
        movies = archive.read('ml-1m/movies.dat').decode('latin1').splitlines()
    names = sorted(set(tag for record in movies for tag in record.split('::')[-1].split('|')))
    domains = genre_mask(genres, names)
    later_rows = subsequent(tails(r, dev, later, domains), domains)
    batch = build(later_rows, domains, False)
    d = batch.data
    families = np.bincount(batch.family).tolist()
    checked(families == [32, 69, 58] and len(later_rows) == 423, 'later users')
    base, counts, x, _ = features(old, genres)
    target = film_prior(old, counts, 5)
    roots = {k: teach(d, k, x, base, counts) for k in HISTORIES}
    quota = allowance(roots[24].cov, blank(d.n, x, counts).prior[:-1], moment(x, counts))
    weights = np.random.default_rng(18866).multinomial(d.n, np.full(d.n, 1./d.n), size=5000)/d.n
    mask, vals, active_stats = replay(batch, roots[24], 24, quota, x, counts, base, target)
    even_mask, even, _ = replay(batch, roots[24], 24, quota, x, counts, base, target, False)
    shared, live = synchronized(batch, roots, quota, x, counts, target)
    checked(np.array_equal(live, mask) and np.allclose(shared[24], vals['brier'],
            atol=1.e-13, rtol=0.), 'synchronization')
    fixed, control = synchronized(batch, roots, quota, x, counts, target, fixed=True)
    full, _ = synchronized(batch, roots, np.full(d.n, 16), x, counts, target)
    constant, _ = synchronized(batch, roots, np.full(d.n, 13), x, counts, target)
    simple, _ = synchronized(batch, roots, np.full(d.n, 13), x, counts, target, fixed=True)
    scores = dict(active=shared[24], uniform=even['brier'], fixed=fixed[24],
                  fresh=full[0], full=full[24], flat13=constant[24], fixed13=simple[24],
                  **{f'h{k}': v for k, v in shared.items()})
    contrasts = {a+'-'+b: interval(scores[a]-scores[b], weights) for a, b in
                 [('active', 'uniform'), ('active', 'fixed'), ('flat13', 'fixed13'),
                  ('active', 'fresh'), ('active', 'full'), ('active', 'h0'), ('active', 'h8'),
                  ('active', 'h16'), ('fixed', 'full'), ('fixed', 'fresh')]}
    active_stats = {k: v for k, v in active_stats.items()
                    if not k.endswith('_ms') and k != 'study_s'}
    result = dict(plan=LOCK, progress=batch.availability, people=d.n, families=families,
                  stats=active_stats, paid13=13*d.n, paid16=16*d.n,
                  receipt_changes=dict(fixed=int((live != control).sum()),
                                       uniform=int((live != even_mask).sum())),
                  brier={k: interval(v, weights) for k, v in scores.items()}, contrasts=contrasts)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result)


if __name__ == '__main__':
    main()
