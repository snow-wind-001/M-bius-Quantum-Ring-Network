"""Blind later outcomes and a history-dependent allowance, E14 second temporal test."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.buoy_natural import (
    ARCHIVE, BASE, ROOT, batches, bootstrap, embedding, interval, marks, metrics, partitions,
    popularity, readout, source, spacing,
)
from mqr.studies.buoy_natural import adapt, allowance
from mqr.studies.harbor_natural import checked

PLAN = ROOT/"analysis/buoy_natural_followup.md"
LOCK = "327e5bb3a71af77a896faaf26ee17f789f7846fc2b5ed8dd1bbae6e8b4180493"
OUT = ROOT/"analysis/results/buoy_natural_followup.json"
ARMS = ("adaptive", "all8", "last7", "last6", "last4", "reset8", "even", "random",
        "forget_mean", "forget_cov")


def buy(name: str, k: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Plan positions before any feedback from this phase is delivered."""
    checked(name in ARMS and k.ndim == 1 and k.dtype.kind == "i"
            and np.all((0 <= k) & (k <= 8)), "allowance")
    if name in ("all8", "reset8", "last7", "last6", "last4"):
        k = np.full_like(k, int(name[-1]))
    if name == "even":
        return np.stack([spacing(j) for j in range(9)])[k]
    if name == "random":
        return rng.random((len(k), 8)).argsort(1).argsort(1) < k[:, None]
    return np.arange(8)[None, :] >= 8-k[:, None]


def assess(predictions: dict, target: np.ndarray, mask: np.ndarray) -> dict:
    counts = mask.sum((1, 2))
    active = counts > 0
    weights = bootstrap(int(active.sum()))
    v = {name: {k: (a*mask).sum((1, 2))[active]/counts[active]
                for k, a in metrics(q, target).items()} for name, q in predictions.items()}
    arms = {name: {k: interval(a, weights) for k, a in scores.items()} for name, scores in v.items()}
    pairs = [("adaptive", name) for name in ARMS[1:]]
    pairs.extend([(arm, "all8") for arm in ("last7", "last6", "last4")])
    relative = {a+"-"+b: {k: interval(v[a][k]-v[b][k], weights) for k in v[a]} for a, b in pairs}
    return dict(users=int(active.sum()), targets=int(counts.sum()), arms=arms, paired=relative)


def evaluate(phases: list, prior: np.ndarray, x: np.ndarray,
             counts: np.ndarray, genres: np.ndarray) -> dict:
    n = len(phases[-1].y)
    checked(len(phases) == 12 and all(len(p.y) == n for p in phases), "follow-up inputs")
    second = x.T @ (x*(counts/counts.sum())[:, None])
    tags = (genres > 0).astype(np.int64) @ (1 << np.arange(genres.shape[1]))
    rng = np.random.default_rng(18159)
    state, warm = None, []
    for p in phases[:6]:
        owed = marks(p, x, prior, np.ones((n, 8), dtype=bool))
        state, costs = adapt(owed, BASE, state)
        warm.append(costs)
    states = {name: state for name in ARMS}
    results, fees = {name: [] for name in ARMS}, {name: [] for name in ARMS}
    prior_movies = [p.movies for p in phases[:6]]
    last_count = np.full(n, 8)
    changes = np.zeros(n, int)
    unseen, logs = [], []
    for phase in phases[6:]:
        k, ratio = allowance(states["adaptive"], second, BASE)
        checked((k <= last_count).all(), "nonincreasing allowance")
        changes += (k < last_count)
        last_count = k.copy()
        info = dict(uncertainty=float(ratio.mean()), counts=np.bincount(k, minlength=9).tolist(),
                    per_person=float(k.mean()), risk={})
        for name in ARMS:
            mask = buy(name, k, rng)
            ledger = marks(phase, x, prior, mask)
            past = None if name == "reset8" else states[name]
            remove = name[7:] if name.startswith("forget_") else "none"
            states[name], logs_k = adapt(ledger, BASE, past, remove)
            fees[name].append(logs_k)
            pred = readout(states[name], phase, prior, x, BASE)
            results[name].append(pred)
            info["risk"][name] = float(((pred-phase.outcome)**2).mean())
        logs.append(info)
        past_tags = tags[np.column_stack(prior_movies)]
        unseen.append(~(past_tags[:, None, :] == tags[phase.target][:, :, None]).any(2))
        prior_movies.append(phase.movies)
    paid = {name: sum(v["paid"] for v in logs) for name, logs in fees.items()}
    for arm in ("even", "random", "forget_mean", "forget_cov"):
        checked(paid[arm] == paid["adaptive"], "matched purchase counts")
    target = np.stack([p.outcome for p in phases[6:]], axis=1)
    pred = {name: np.stack(s, axis=1) for name, s in results.items()}
    scores = assess(pred, target, np.ones_like(target, bool))
    new = assess(pred, target, np.stack(unseen, axis=1))
    paired = scores["paired"]
    gate = (paired["adaptive-all8"]["brier"][2] < .002
            and paired["adaptive-reset8"]["brier"][2] < 0 and paid["adaptive"] < paid["all8"])
    return dict(users=n, prep=n*48, prestats=warm, paid=paid, fees=fees, logs=logs,
                count_drops=np.bincount(changes, minlength=7).tolist(), gate=bool(gate),
                scores=scores, unseen=new)


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "follow-up checksum")
    records, genres = source()
    old, _, later = partitions(records)
    _, prior, _, counts = popularity(old, len(genres), 10)
    x = embedding(old, genres, prior, counts)
    stream = batches(later, 12)
    n = len(stream[-1].y)
    checked(n == 556, "follow-up active users")
    phases = [type(p)(p.movies[:n], p.time[:n], p.y[:n],
                      p.target[:n], p.after[:n], p.outcome[:n]) for p in stream]
    report = evaluate(phases, prior, x, counts, genres)
    report.update(plan=LOCK, data=ARCHIVE, inherited=386655, bootstrap=[18154, 5000], ring=BASE,
                  scripts={str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__), ROOT/"mqr/studies/buoy_natural.py",
                                     ROOT/"experiments/buoy_natural.py",
                                     ROOT/"mqr/studies/harbor_natural.py",
                                     ROOT/"experiments/harbor_natural.py")})
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["gate"], report["paid"])
    for k, v in report["scores"]["paired"].items():
        print(k, np.round(v["brier"], 6))


if __name__ == "__main__":
    main()
