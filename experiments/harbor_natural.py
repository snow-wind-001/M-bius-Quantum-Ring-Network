"""E13 offline next-rating prediction. Local MovieLens 1M only. No individual outputs."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

import numpy as np

from mqr.studies.harbor_natural import (
    buy_pairs, checked, novelty, online, personalize, predict, public_check, write_ring,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/".external/harbor_natural_ml1m.zip"
OUT = ROOT/"analysis/results/harbor_natural.json"
PLAN = ROOT/"analysis/harbor_natural.md"
LOCK = "2472a72abca0d04ea70625495519af5da9b61855aaef9a0623cf82a0bc842d82"
ARCHIVE = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
SOURCE = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
BUDGET = 16


def source() -> tuple:
    """Read only anonymous ratings and genre fields in memory."""
    checked(sha256(DATA.read_bytes()).hexdigest() == ARCHIVE, "archive checksum")
    with zipfile.ZipFile(DATA) as src:
        data = src.read("ml-1m/ratings.dat").replace(b"::", b" ")
        films = src.read("ml-1m/movies.dat").decode("latin1").splitlines()
    records = np.fromstring(data.decode("ascii"), dtype=np.int64, sep=" ").reshape(-1, 4)
    checked(records.shape == (1000209, 4), "rating count")
    genres = {int(row.split("::")[0]): row.split("::")[-1].split("|") for row in films}
    names = sorted(set(t for tags in genres.values() for t in tags))
    x = np.zeros((max(genres)+1, len(names)))
    for k, tags in genres.items():
        x[k, [names.index(t) for t in tags]] = 1./np.sqrt(len(tags))
    checked(np.all(np.linalg.norm(x[records[:, 1]], axis=1) > 0), "missing genre")
    return records, x


def partitions(records: np.ndarray, a: int = 2400, b: int = 4200) -> tuple:
    """First appearances define global time fences. Old histories never cross a fence."""
    seq = records[np.lexsort((records[:, 1], records[:, 3], records[:, 0]))]
    users = np.split(seq, np.flatnonzero(np.diff(seq[:, 0]))+1)
    starts = np.sort([u[0, 3] for u in users])
    first, last = starts[a], starts[b]
    checked(first < last, "calendar cuts")
    old = seq[seq[:, 3] < first]
    dev = [u[u[:, 3] < last] for u in users if first <= u[0, 3] < last]
    test = [u for u in users if u[0, 3] >= last]
    checked(old[:, 3].max() < min(u[:, 3].min() for u in dev)
            and max(u[:, 3].max() for u in dev) < min(u[:, 3].min() for u in test),
            "future feedback in old cohort")
    return old, dev, test


@dataclass(frozen=True)
class Batch:
    movies: np.ndarray
    time: np.ndarray
    y: np.ndarray
    target: np.ndarray
    delay: np.ndarray
    outcome: np.ndarray
    mask: np.ndarray
    first: np.ndarray
    coverage: dict


def episodes(users: list) -> Batch:
    """Strictly later first timestamp and first 16 after t16. Padding never contributes."""
    support, exam, lengths = [], [], []
    short = tied = null = 0
    for u in users:
        if len(u) < BUDGET:
            short += 1
            continue
        boundary = u[BUDGET-1, 3]
        tied += int(len(u) > BUDGET and u[BUDGET, 3] == boundary)
        future = u[u[:, 3] > boundary][:BUDGET]
        if not len(future):
            null += 1
            continue
        support.append(u[:BUDGET])
        lengths.append(len(future))
        # A repeated padding row avoids out-of-domain movie IDs even in masked positions.
        exam.append(future[np.minimum(np.arange(BUDGET), len(future)-1)])
    past, q = np.stack(support), np.stack(exam)
    valid = np.arange(BUDGET) < np.array(lengths)[:, None]
    first = valid & (q[:, :, 3] == q[:, :1, 3])
    delay = q[:, :, 3]-past[:, -1:, 3]
    checked(np.all(delay > 0), "strict future")
    coverage = dict(available=len(users), prefix_short=short, no_future=null, tied=tied,
                    studied=len(past), first=int(first.sum()), tail=int(valid.sum()))
    return Batch(past[:, :, 1], past[:, :, 3], (past[:, :, 2] >= 4).astype(float),
                 q[:, :, 1], delay, (q[:, :, 2] >= 4).astype(float), valid, first, coverage)


def popularity(old: np.ndarray, size: int, pseudo: float) -> tuple:
    movie = old[:, 1]
    liked = old[:, 2] >= 4
    base = float(np.mean(liked))
    counts = np.bincount(movie, minlength=size)
    wins = np.bincount(movie, weights=liked, minlength=size)
    prior = (wins+pseudo*base)/(counts+pseudo)
    frequency = np.floor(np.log2(np.maximum(1, counts))).astype(int)+1
    frequency[counts == 0] = 0
    group = frequency[movie]
    bins = (np.bincount(group, weights=liked, minlength=frequency.max()+1)+10*base)/(
        np.bincount(group, minlength=frequency.max()+1)+10)
    return base, prior, bins[frequency], counts


def embedding(old: np.ndarray, genres: np.ndarray, prior: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Eight low-rank coordinates from the pre-fence residual matrix only."""
    users, u = np.unique(old[:, 0], return_inverse=True)
    film = old[:, 1]
    err = (old[:, 2] >= 4).astype(float)-prior[film]
    err -= (np.bincount(u, weights=err)/np.bincount(u))[u]
    mat = np.zeros((len(users), len(genres)))
    mat[u, film] = err
    rng = np.random.default_rng(15171)
    z = rng.normal(size=(mat.shape[1], 16))
    for _ in range(5):
        z = np.linalg.qr(mat.T @ (mat @ z), mode="reduced")[0]
    _, _, basis = np.linalg.svd(mat @ z, full_matrices=False)
    latent = z @ basis[:8].T
    latent /= np.maximum(np.linalg.norm(latent, axis=1, keepdims=True), 1.e-10)
    latent *= (counts/(counts+20))[:, None]
    return np.column_stack((np.ones(len(latent)), genres, latent))


def risk(batch: Batch, prediction: np.ndarray) -> float:
    return float(np.mean(np.sum(batch.first*(prediction-batch.outcome)**2, axis=1)/batch.first.sum(1)))


def offered(batch: Batch, prior: np.ndarray, x: np.ndarray, buy: np.ndarray,
            direct: bool = False) -> np.ndarray:
    paid = np.zeros(batch.y.shape)
    paid[buy] = batch.y[buy]-prior[batch.movies[buy]]
    return write_ring(x[batch.movies], batch.time, paid, buy, direct=direct)


def fit(batch: Batch, prior: np.ndarray, x: np.ndarray) -> tuple:
    """Choose priors strictly on the middle cohort. All budgets then use the same choices."""
    h = offered(batch, prior, x, np.ones_like(batch.y, dtype=bool))
    scalar = (.02, .06, .15, .33, 1.)
    blocks = list(product((.06, .15, .33), (0., .04, .16), (0., .04, .16)))
    grid = dict(bias=[(a, 0., 0., 0., 120.) for a in scalar],
                equal=[(a, a, a, 0., 120.) for a in scalar],
                learned=[(*u, 0., 120.) for u in blocks],
                ring=[(*u, d, seconds) for u in blocks for d, seconds in
                      ((0., 120.), (.08, 120.), (.08, 3600.), (.32, 120.), (.32, 3600.))])
    cache = {}
    choices = {}
    for name, candidates in grid.items():
        for params in candidates:
            if params not in cache:
                p = predict(personalize(h, params), x[batch.target], prior[batch.target], batch.delay, params)
                cache[params] = risk(batch, p)
        choices[name] = min(candidates, key=cache.get)
    return choices, {k: cache[v] for k, v in choices.items()}


def policies(batch: Batch, x: np.ndarray, params: tuple, threshold: np.ndarray) -> dict:
    n = len(batch.y)
    random = np.random.default_rng(15172).random((n, 8)) < .5
    score = novelty(x[batch.movies], batch.time, params)
    mask = {str(k): np.broadcast_to(np.arange(16) < k, (n, 16)) for k in (2, 4, 8, 16)}
    return dict(mask, spaced=buy_pairs(np.zeros_like(random)), random=buy_pairs(random),
                active=buy_pairs(score >= threshold))


def metrics(batch: Batch, predictions: dict, mask: np.ndarray) -> dict:
    sizes = mask.sum(1)

    def mean(x: np.ndarray) -> np.ndarray:
        return np.sum(mask*x, axis=1)/sizes

    values = {}
    for k, p in predictions.items():
        v, y = np.clip(p, 1.e-6, 1.-1.e-6), batch.outcome
        values[k] = dict(brier=mean((p-y)**2), accuracy=mean((p >= .5) == y),
                         logloss=mean(-y*np.log(v)-(1-y)*np.log1p(-v)))
    return values


def summarize(rows: dict, strongest: str, weights: np.ndarray) -> dict:
    def interval(x: np.ndarray) -> list:
        return [float(x.mean()), *np.quantile(weights @ x, [.025, .975]).tolist()]

    arms = {k: {metric: interval(v) for metric, v in result.items()} for k, result in rows.items()}
    contrasts = {}
    for a, b in (("ring16", "equal16"), ("ring16", "learned16"), ("learned16", "equal16"),
                 ("ring16", "item"), ("ring16", "bias16"), ("ring16", "reversed"),
                 ("active", "random"), ("active", "spaced"), ("active", "ring8"),
                 ("active", "ring16"), ("active", "item"), ("active", strongest),
                 ("ring16", strongest), ("ring8", "ring16")):
        contrasts[f"{a}-{b}"] = {k: interval(rows[a][k]-rows[b][k]) for k in rows[a]}
    passed = (contrasts["active-ring16"]["brier"][2] < .002
              and contrasts["active-item"]["brier"][2] < 0)
    return dict(arms=arms, paired=contrasts, half_budget=passed)


def main() -> None:
    marker = b"<!-- END_FIXED_PLAN -->\n"
    head, sep, _ = PLAN.read_bytes().partition(marker)
    checked(sha256(head+sep).hexdigest() == LOCK, "plan digest")
    records, genres = source()
    old, dev_users, later = partitions(records)
    dev = episodes(dev_users)
    size = len(genres)
    pseudo = min((2, 10, 50), key=lambda a: risk(dev, popularity(old, size, a)[1][dev.target]))
    base, prior, frequency, counts = popularity(old, size, pseudo)
    x = embedding(old, genres, prior, counts)
    params, scores = fit(dev, prior, x)
    threshold = np.median(novelty(x[dev.movies], dev.time, params["ring"]), axis=0)
    simple = {"bias16": scores["bias"], "equal16": scores["equal"],
              "item": risk(dev, prior[dev.target]),
              "mean16": risk(dev, dev.y.mean(1, keepdims=True))}
    strongest = min(simple, key=simple.get)
    print("Frozen development choices", pseudo, params, strongest, flush=True)

    test = episodes(later)
    buy = policies(test, x, params["ring"], threshold)
    bank = dict(global_rate=np.full_like(test.outcome, base), hot=frequency[test.target],
                item=prior[test.target], mean16=np.broadcast_to(test.y.mean(1, keepdims=True), test.y.shape))
    charges = dict(global_rate=0, hot=0, item=0, mean16=16)
    equivalence = {}
    for label, mask in buy.items():
        history = offered(test, prior, x, mask)
        if label == "16":
            checked(np.array_equal(history, offered(test, prior, x, mask, direct=True)), "array baseline")
            all_coef = personalize(history, params["ring"])
        configs = params if label == "16" else {"ring": params["ring"]}
        for name, prior_params in configs.items():
            model = name+label if label.isdigit() else label
            weight = personalize(history, prior_params)
            sequential = online(history, prior_params)
            equivalence[model] = float(np.max(np.abs(weight-sequential)))
            checked(equivalence[model] < 1.e-10, "sequential and kernel updates disagree")
            bank[model] = predict(weight, x[test.target], prior[test.target], test.delay, prior_params)
            charges[model] = int(mask[0].sum())
            if model == "ring16":
                swapped = personalize(history, prior_params, reverse=True)
                bank["reversed"] = predict(swapped, x[test.target], prior[test.target], test.delay,
                                           prior_params)
                charges["reversed"] = 16
    n = len(test.y)
    resample = np.random.default_rng(15181).multinomial(n, np.full(n, 1/n), size=5000)/n
    assessments = {name: summarize(metrics(test, bank, panel), strongest, resample)
                   for name, panel in (("next", test.first), ("tail", test.mask))}
    hottest = counts.argsort()[-32:]
    protection = public_check(all_coef, np.argsort(test.time[:, -1], kind="stable"),
                              x[hottest], prior[hottest])
    report = dict(plan=LOCK, data=ARCHIVE, source=SOURCE,
                  scripts={str(f.resolve().relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in
                           (Path(__file__), ROOT/"mqr/studies/harbor_natural.py")},
                  training=dict(users=len(np.unique(old[:, 0])), paid=len(old), prior=base,
                                pseudocount=pseudo, params=params, dev_brier=scores, strongest=strongest),
                  development=dict(**dev.coverage, tuned_labels=len(dev.y)*16+dev.coverage["first"]),
                  evaluation=dict(**test.coverage, positive=float(np.mean(test.outcome[test.first])),
                                  cold=int((counts[test.target[test.first]] == 0).sum())),
                  online_errors=equivalence,
                  costs=dict(labels=charges, ring_bytes=history.nbytes//n, coefficients=all_coef.shape[1],
                             online_filter_bytes=(all_coef.shape[1]**2+all_coef.shape[1]+1)*8,
                             movie_table_bytes=x.nbytes+prior.nbytes, direct_equal=True),
                  bootstrap=[15181, 5000], assessments=assessments, protection=protection)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["evaluation"], assessments["next"]["half_budget"], protection)


if __name__ == "__main__":
    main()
