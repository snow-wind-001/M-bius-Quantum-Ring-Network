"""E17. User-clustered transfer across disjoint genres and one-bit tasks."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter
import zipfile

import numpy as np

from experiments.harbor_natural import ARCHIVE, DATA, ROOT, SOURCE, partitions, source
from experiments.keel_human import blank, features, interval
from experiments.keel_ratings import CACHE
from mqr.studies.harbor_natural import checked
from mqr.studies.keel_human import Personalized

PLAN = ROOT/'analysis/sail_human_plan.md'
LOCK = '844c2b79479c84ba18721327343b83a1bfb5db60de3f72aa3bffb1232395c2e3'
OUT = ROOT/'analysis/results/sail_human.json'
HISTORIES = (0, 8, 16, 24)
BUDGETS = (0, 4, 8, 12, 16)
A = ('Comedy', 'Drama', 'Romance')


def genre_mask(g: np.ndarray, names: list[str]) -> np.ndarray:
    """Return 0, 1 or -1 per movie. Reject cross-domain and missing tags."""
    left = np.array([name in A for name in names])
    a, b = (g[:, left] > 0).any(1), (g[:, ~left] > 0).any(1)
    return np.where(a ^ b, b.astype(np.int64), -1)


def trajectory(u: np.ndarray, domain: np.ndarray, start: int) -> list[np.ndarray]:
    """Read four strictly separated blocks, skipping extra ties across boundaries."""
    checked(start in (0, 1) and np.all(np.diff(u[:, 3]) >= 0), 'order')
    last = -1
    stages = []
    for k, size in ((start, 24), (start, 8), (1-start, 16), (1-start, 16)):
        rows = u[(u[:, 3] > last) & (domain[u[:, 1]] == k)][:size]
        if len(rows) < size:
            break
        stages.append(rows)
        last = rows[-1, 3]
    return stages


@dataclass
class Cohort:
    """Movie records [trajectories, items, 4], group numbers remain local."""
    source: np.ndarray
    revisit: np.ndarray
    support: np.ndarray
    test: np.ndarray
    group: np.ndarray
    direction: np.ndarray

    @property
    def n(self) -> int:
        return len(self.group)

    def by_person(self, score: np.ndarray) -> np.ndarray:
        return np.bincount(self.group, weights=score)/np.bincount(self.group)


def build(users: list[np.ndarray], g: np.ndarray, names: list[str]) -> tuple[Cohort, list]:
    """Each direction is replayed from scratch. Only bootstrap paired users once."""
    domain = genre_mask(g, names)
    coverage = np.zeros((2, 4), dtype=np.int64)
    selected = []
    for uid, user in enumerate(users):
        for start in (0, 1):
            path = trajectory(user, domain, start)
            coverage[start, :len(path)] += 1
            if len(path) == 4:
                selected.append((uid, start, *path))
    fields = [np.stack(v) for v in zip(*selected)]
    _, ids = np.unique(fields[0], return_inverse=True)
    trial = Cohort(*fields[2:], ids, fields[1])
    all_seen = np.concatenate(fields[2:], axis=1)[:, :, 1]
    checked((np.diff(np.sort(all_seen), axis=1) > 0).all(), 'repeated movie')
    tags = g[all_seen] > 0
    checked(not (tags[:, :32].any(1) & tags[:, 32:].any(1)).any(), 'shared genre')
    return trial, coverage.tolist()


def film_prior(old: np.ndarray, counts: np.ndarray, threshold: int) -> np.ndarray:
    """Use only the pre-fence ratings with the same smoothing as E13."""
    wins = old[:, 2] >= threshold
    total = np.bincount(old[:, 1], weights=wins, minlength=len(counts))
    return (total+10*wins.mean())/(counts+10)


def mask(n: int, paid: int) -> np.ndarray:
    """Uniformly spend exactly paid bits over n support opportunities."""
    checked(n > 0 and 0 <= paid <= n, 'budget')
    return np.diff(np.arange(n+1)*paid//n).astype(bool)


def step(state: Personalized, records: np.ndarray, x: np.ndarray, base: np.ndarray,
         threshold: int, buy: bool, fake: np.ndarray | None = None) -> dict:
    """One receipt per selected item, only threshold indicators reach the filter."""
    film = records[:, 1]
    paid = state.request(x[film], records[:, 3], base[film], 'replay',
                         np.full(len(film), buy, dtype=bool))
    if fake is None:
        bits = (records[paid, 2] >= threshold).astype(float)
    else:
        bits = fake[paid]
    return state.settle(bits)


@dataclass(frozen=True)
class Snapshot:
    """Static posterior after teaching. Old transient bias is deliberately dropped."""
    mean: np.ndarray
    cov: np.ndarray

    @classmethod
    def capture(cls, model: Personalized) -> Snapshot:
        mean = model.live.copy()
        cov = model.cov[:, :-1, :-1].copy()
        mean.flags.writeable = cov.flags.writeable = False
        return cls(mean, cov)

    def recall(self, data: Cohort, x: np.ndarray, prior: np.ndarray) -> np.ndarray:
        return old_scores(self.mean, data, x, prior)

    def initialize(self, new: Personalized, mean: float, weight: float) -> None:
        """Mix only long-term factors with a fresh prior, in [users,features]."""
        checked(np.all(new.clock == -1) and 0 <= mean <= 1 and 0 <= weight <= 1 and
                new.live.shape == self.mean.shape, 'transfer')
        new.mean[:, :-1] = new.live[:] = mean*self.mean
        new.cov[:, :-1, :-1] = weight*self.cov+(1-weight)*np.diag(new.prior[:-1])


def old_scores(mean: np.ndarray, data: Cohort, x: np.ndarray, prior: np.ndarray) -> np.ndarray:
    i = data.revisit[:, :, 1]
    return (prior[i]+np.einsum('nkd,nd->nk', x[i], mean)).clip(0., 1.)


def teach(data: Cohort, h: int, x: np.ndarray, base: np.ndarray,
          counts: np.ndarray, arm: str = 'carry') -> Snapshot:
    """Only the last h of the same 24 eligible old-domain opportunities are paid."""
    checked(h in HISTORIES, 'old costs')
    state = blank(data.n, x, counts, bias=arm == 'bias')
    rng = np.random.default_rng(17966)
    for j in range(24-h, 24):
        fake = rng.integers(2, size=data.n).astype(float) if arm == 'coin' else None
        step(state, data.source[:, j], x, base, 4, True, fake)
    return Snapshot.capture(state)


def run(data: Cohort, x: np.ndarray, counts: np.ndarray, base: np.ndarray,
        target: np.ndarray, threshold: int, old: Snapshot, h: int, budget: int,
        weights: np.ndarray, arm: str = 'carry') -> tuple[dict, dict]:
    """Transfer to a fresh target route. Protect the immutable old long-term route."""
    tic = perf_counter()
    student = blank(data.n, x, counts)
    rate, weight = 2**-.5, .5
    if arm == 'copy':
        rate = weight = 1.
    elif arm in ('mean', 'bias'):
        weight = 0.
    elif arm == 'cov':
        rate = 0.
    if h:
        old.initialize(student, rate, weight)
    reference = old.recall(data, x, base)
    # Deployment keeps the old mean only. The archive and checks belong to evaluation.
    frozen = old.mean.copy()
    frozen.flags.writeable = False
    old_y = data.revisit[:, :, 2] >= 4
    init_ms = 1000*(perf_counter()-tic)
    costs = mask(16, budget)
    lookup_s = update_s = 0.
    checks = flipped = 0
    movement = 0.
    scale = direction = None
    for j, paid in enumerate(costs):
        r = data.support[:, j]
        if paid and scale is None:
            # Pre-update gain for the first new paid input, with zero time cross-terms.
            z = np.column_stack((x[r[:, 1]], np.ones(data.n)))
            v = np.einsum('nij,nj->ni', student.cov, z)
            u = z*student.prior
            nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
            direction = np.rad2deg(np.arccos(((v*u).sum(1)/(nu*nv)).clip(-1., 1.)))
            scale = (nv/nu)*(1+(u*z).sum(1))/(1+(v*z).sum(1))
        tic = perf_counter()
        stats = step(student, r, x, target, threshold, bool(paid))
        update_s += perf_counter()-tic
        movement += stats['online_norm']
        if paid and h:
            tic = perf_counter()
            after = old_scores(frozen, data, x, base)
            checked(np.array_equal(reference, after), 'frozen route changed')
            checks += after.size
            flipped += int(np.sum((reference >= .5) != (after >= .5)))
            lookup_s += perf_counter()-tic
    tic = perf_counter()
    film = data.test[:, :, 1]
    prediction = student.predict(x[film], data.test[:, :, 3], target[film])
    predict_s = perf_counter()-tic
    truth = data.test[:, :, 2] >= threshold
    brier = ((prediction-truth)**2).mean(1)
    metrics = dict(brier=brier, accuracy=((prediction >= .5) == truth).mean(1),
                   old_brier=((reference-old_y)**2).mean(1))
    values = {k: data.by_person(v) for k, v in metrics.items()}
    if budget:
        values.update(first_angle=data.by_person(direction), first_gain_ratio=data.by_person(scale))
    result = dict(scores={k: interval(v, weights) for k, v in values.items()},
                  by_source=[float(brier[data.direction == k].mean()) for k in (0, 1)],
                  threshold=threshold, old=h, new=budget, total=(h+budget)*data.n,
                  new_bytes=student.nbytes(), frozen_bytes=frozen[0].nbytes if h else 0,
                  checks=checks, flips=flipped, movement=movement,
                  init_ms=init_ms, update_ms=1000*update_s, predict_ms=1000*predict_s,
                  review_ms=1000*lookup_s)
    return result, values


def bounds(loss: np.ndarray, baseline: int, weights: np.ndarray) -> dict:
    """Uniform one-sided upper bounds for paired mean differences over one grid."""
    delta = loss-loss[:, baseline:baseline+1]
    mean = delta.mean(0)
    radius = float(np.quantile((weights @ delta-mean).max(1), .95))
    upper = mean+radius
    upper[baseline] = 0.
    grid = upper.reshape(len(HISTORIES), len(BUDGETS))
    return dict(radius=radius, upper=grid.tolist(), minimum=[
        next((k for k, u in zip(BUDGETS, row) if u < .002), None) for row in grid])


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'plan')
    records, genres = source()
    old, _, users = partitions(records)
    with zipfile.ZipFile(DATA) as src:
        movies = src.read('ml-1m/movies.dat').decode('latin1').splitlines()
    names = sorted(set(tag for row in movies for tag in row.split('::')[-1].split('|')))
    data, coverage = build(users, genres, names)
    checked([row[-1] for row in coverage] == [374, 390], 'coverage')
    n = int(data.group.max())+1
    weights = np.random.default_rng(17769).multinomial(n, np.full(n, 1./n), size=5000)/n
    base, counts, x, plain = features(old, genres)
    checked(np.array_equal(base, film_prior(old, counts, 4)), 'prior')
    target = film_prior(old, counts, 5)
    outcomes, vectors = {}, {}

    def evaluate(label: str, inputs: np.ndarray, task: int, snap: Snapshot, h: int,
                 budget: int, arm: str) -> None:
        outcomes[label], vectors[label] = run(data, inputs, counts, base,
                                              target if task == 5 else base, task,
                                              snap, h, budget, weights, arm)

    grid = []
    for h in HISTORIES:
        root = teach(data, h, x, base, counts)
        for k in BUDGETS:
            name = f'h{h}_k{k}'
            evaluate(name, x, 5, root, h, k, 'carry')
            grid.append(vectors[name]['brier'])
        if h in (0, 24):
            for k in (8, 16):
                evaluate(f'four_h{h}_k{k}', x, 4, root, h, k, 'carry')
    for arm in ('mean', 'cov', 'copy', 'coin', 'no_title', 'bias'):
        inputs = plain if arm == 'no_title' else x
        snap = teach(data, 24, inputs, base, counts, arm) if arm in ('coin','no_title','bias') else root
        evaluate(arm, inputs, 5, snap, 24, 8, arm)
    y = np.stack(grid, 1)
    report = dict(source=SOURCE, archive=ARCHIVE, plan=LOCK, title=sha256(CACHE.read_bytes()).hexdigest(),
                  old_shared=len(old), prior_dev_charges=31961, bootstrap=5000,
                  people=n, paths=data.n, coverage=coverage, directions_overlap=data.n-n,
                  before_gap_s=np.quantile(data.support[:, 0, 3]-data.source[:, -1, 3],
                                           [.1, .5, .9]).tolist(),
                  after_gap_s=np.quantile(data.test[:, 0, 3]-data.support[:, -1, 3],
                                          [.1, .5, .9]).tolist(),
                  rates={str(k): float((data.test[:, :, 2]>=k).mean()) for k in (4, 5)},
                  methods=outcomes, grid=y.mean(0).reshape(4, 5).tolist(),
                  fresh=bounds(y, 4, weights), full=bounds(y, 19, weights),
                  comparisons={})
    for main_arm, controls in (
            ('h24_k8', ('h0_k8', 'h0_k16', 'h24_k16', 'h24_k0', 'mean', 'cov', 'copy',
                        'coin', 'no_title', 'bias')),
            ('four_h24_k8', ('four_h0_k8', 'four_h0_k16', 'four_h24_k16')),
            ('mean', ('h0_k8', 'bias')), ('cov', ('h0_k8',)), ('h24_k0', ('h0_k0',))):
        for alternative in controls:
            report['comparisons'][main_arm+'-'+alternative] = {
                k: interval(vectors[main_arm][k]-vectors[alternative][k], weights)
                for k in ('brier', 'accuracy')}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print('clustered users', n, 'paths', data.n, 'main', outcomes['h24_k8']['scores'])
    print('main minus fresh-full', report['comparisons']['h24_k8-h0_k16'])


if __name__ == '__main__':
    main()
