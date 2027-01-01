"""E31. MovieLens 1M replay from two existing local archives, aggregate output only."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import resource
from time import perf_counter

import numpy as np

from experiments.harbor_natural import ARCHIVE, ROOT, SOURCE, embedding, partitions, source
from experiments.keel_ratings import CACHE
from mqr.studies.arc_real import (
    Batch, Catalog, CHEAP, COSTS, FULL, NAMES, TRUTH, bits, fit, replay, require, trajectory,
)

PLAN = ROOT / "analysis/arc_real_plan.md"
LOCK = "ac24c75d7e770cc24f0885b039db40779f7c419f136443120e796b2b0af693a9"
TITLES = "b6558c42c8b55a24196dd82494d8a21e429dbdb7c26d65ca0e44ab16d7122dc6"
OUT = ROOT / "analysis/results/arc_real.json"
SEEDS = (3101, 3102, 3103)


def load() -> tuple[Catalog, Batch, Batch, dict]:
    """Time partitions are simultaneous user partitions. Reuse E13 features with E16 cache."""
    require(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "plan")
    require(sha256(CACHE.read_bytes()).hexdigest() == TITLES, "frozen features")
    records, genre = source()
    public, donor, held = partitions(records)
    del records
    cut = sorted(u[0, 3] for u in held)[920]
    early = [u[u[:, 3] < cut] for u in held if u[0, 3] < cut]
    late = [u for u in held if u[0, 3] >= cut]
    groups = (donor, early, late)
    seen = set(np.unique(public[:, 0]))
    start, last = int(public[:, 3].min()), int(public[:, 3].max())
    info = dict(public=dict(users=len(seen), rows=len(public), first=start, last=last))
    prepared = []
    for name, seed, users in zip(("donor", "early", "late"), SEEDS, groups):
        who = {u[0, 0] for u in users}
        require(not seen.intersection(who) and len(who) == len(users), "user overlap")
        seen.update(who)
        first = min(int(u[0, 3]) for u in users)
        require(first > last, "calendar overlap")
        last = max(int(u[-1, 3]) for u in users)
        batch, coverage = Batch.make(users, seed)
        info[name] = dict(first=first, last=last, **coverage)
        prepared.append(batch)
    require(len(seen) == 6040, "missing users")
    learn, a, b = prepared
    both = Batch(*(np.concatenate([getattr(a, key), getattr(b, key) + (len(a.task) if key == "index" else 0)])
                   for key in Batch.__dataclass_fields__))
    hist = np.zeros((len(genre), 5))
    np.add.at(hist, (public[:, 1], public[:, 2] - 1), 1.)
    count = hist.sum(1)
    prior = ((hist + 10 * hist.sum(0) / len(public)) / (count[:, None] + 10)) @ TRUTH.T
    x = embedding(public, genre, prior[:, 0], count)
    with np.load(CACHE, allow_pickle=False) as cache:
        x = np.column_stack([x, cache["title"]])
    require(x.shape == (len(genre), 35) and np.isfinite(x).all(), "feature dimension")
    return Catalog(x, prior), learn, both, info


def paired(differences: dict[str, np.ndarray], seed: int) -> dict:
    """5,000 paired percentile draws, resampling all questions together for each person."""
    y = np.column_stack(list(differences.values()))
    require(len(y) > 0 and np.isfinite(y).all(), "comparison support")
    rng = np.random.default_rng(seed)
    p = np.ones(len(y)) / len(y)
    samples = np.vstack([rng.multinomial(len(y), p, size=100) @ y / len(y) for _ in range(50)])
    estimates = np.vstack([y.mean(0), np.quantile(samples, [.025, .975], axis=0)])
    return {name: row.tolist() for name, row in zip(differences, estimates.T)}


def metrics(z: np.ndarray, answers: np.ndarray) -> dict:
    return dict(brier=float(np.square(z - answers).mean()),
                accuracy=float(((z >= .5) == answers).mean()))


def attainment(score: np.ndarray) -> dict:
    """[n,5] future accuracy for fixed paid prefixes. Failures remain in denominator."""
    ok = score >= .8
    cumulative = np.maximum.accumulate(ok, axis=1)
    return dict(n=len(ok), reached=ok.sum(0).tolist(), cumulative=cumulative.sum(0).tolist(),
                never=int((~cumulative[:, -1]).sum()),
                below_after_crossing=int((cumulative[:, -1] & ~ok[:, -1]).sum()),
                accuracy=score.mean(0).tolist() if len(ok) else [])


def curves(batch: Batch, y: np.ndarray, branch: dict, table: Catalog, models: dict) -> dict:
    learning, depth = trajectory(batch, table, models["all"])
    cold, _ = trajectory(batch, table, models["fresh"])
    levels = np.array([COSTS.index(k) for k in CHEAP])
    check = learning[:, np.arange(4), levels]
    require(np.max(np.abs(check - branch["transfer"].predictions)) < 1.e-12, "billing")
    require(np.max(np.abs(cold[:, np.arange(4), levels] - branch["fresh"].predictions)) < 1.e-12,
            "restart billing")
    accuracy = ((learning >= .5) == y[:, :, None, :]).mean(-1)
    fresh = ((cold >= .5) == y[:, :, None, :]).mean(-1)
    result = {}
    after = np.broadcast_to(np.arange(4) > 0, batch.task.shape)
    for k, key in enumerate((*NAMES, "pooled")):
        use = after if key == "pooled" else after & (batch.task == k)
        a, b = accuracy[use], fresh[use]
        common = (a[:, 0] < .8) & (b[:, 0] < .8)
        result[key] = dict(episodes=len(a), positive=float(y[use].mean()),
                           transfer=attainment(a), fresh=attainment(b),
                           both_below=dict(transfer=attainment(a[common]), fresh=attainment(b[common])),
                           brier=np.square(learning[use] - y[use, None, :]).mean((0, 2)).tolist(),
                           cold_brier=np.square(cold[use] - y[use, None, :]).mean((0, 2)).tolist())
    change = np.square(depth - y[:, 3, None, :]).mean(-1)
    require(np.max(np.abs(depth[:, 3] - check[:, 3])) < 1.e-12, "history counterfactual")
    delta = {f"depth_{i}_minus_{j}": change[:, i] - change[:, j]
             for i, j in ((3, 0), (3, 1), (3, 2), (2, 1), (1, 0))}
    return dict(purchases=list(COSTS), tasks=result,
                fourth_course=dict(by_past_lessons=change.mean(0).tolist(), contrasts=paired(delta, 3108)))


def evaluate(batch: Batch, table: Catalog, models: dict, early_n: int) -> tuple[dict, dict]:
    """No post-deployment policy choice. Report both course completion and return cohorts."""
    arms = {
        "transfer": ("all", CHEAP, False),
        "full_transfer": ("all", FULL, False),
        "fresh": ("fresh", CHEAP, False),
        "full_fresh": ("fresh", FULL, False),
        "scalar": ("scalar", CHEAP, True),
        "no_title": ("no_title", CHEAP, False),
        "direct": ("all", CHEAP, True),
        "public": ("all", (0,) * 4, True),
    }
    trial, timing = {}, {}
    for key, (model, schedule, direct) in arms.items():
        tick = perf_counter()
        catalog = Catalog(table.x[:, :1], table.prior) if key == "scalar" else table
        trial[key] = replay(batch, catalog, models[model], schedule, direct)
        timing[key] = perf_counter() - tick
    check = [np.max(np.abs(getattr(trial["transfer"], part) - getattr(trial["direct"], part)))
             for part in ("predictions", "old", "refreshed")]
    require(max(check) < 1.e-12, "direct control")
    y = np.stack([bits(batch.exam[:, j], batch.task[:, j]) for j in range(4)], axis=1)
    z = np.stack([bits(batch.revisit[:, j], batch.order[:, j]) for j in range(4)], axis=1)
    # Exclude the most recent lesson from the old-task comparison, even when requested first.
    old = batch.order != batch.task[batch.index, 3, None]
    require(np.all(old.sum(1) == 3), "old task selection")
    by_arm, loss, revisit = {}, {}, {}
    for key, t in trial.items():
        later = t.predictions[:, 1:]
        loss[key] = np.square(later - y[:, 1:]).mean((1, 2))
        revisit[key] = np.square(t.old[old] - z[old]).reshape(len(z), 3, 4).mean((1, 2))
        by_arm[key] = dict(paid=list(arms[key][1]), state_bytes=t.state_bytes,
                           drift=t.drift, decision_drift=t.lost,
                           lessons=[metrics(t.predictions[:, j], y[:, j]) for j in range(4)],
                           after_first=metrics(later, y[:, 1:]),
                           revisit_old=metrics(t.old[old], z[old]),
                           revisit_all=metrics(t.old, z))
    fresh = trial["transfer"].refreshed[old]
    revisit["refresh"] = np.square(fresh - z[old]).reshape(len(z), 3, 4).mean((1, 2))
    contrasts = {key: loss["transfer"] - value for key, value in loss.items()
                 if key not in ("transfer", "direct")}
    memory = {key: revisit["transfer"] - value for key, value in revisit.items()
              if key not in ("transfer", "direct")}
    comparisons = {}
    for i, (key, sel) in enumerate((("pooled", slice(None)), ("early", slice(early_n)),
                                   ("late", slice(early_n, None)))):
        comparisons[key] = paired({k: d[sel] for k, d in contrasts.items()}, 3104 + i)
    upper = comparisons["pooled"]
    primary = upper["fresh"][2] < 0 and max(upper[k][2] for k in ("full_fresh", "full_transfer")) < .002
    return dict(n=len(y), returners=len(z), by_arm=by_arm, contrasts=comparisons, primary=primary,
                beats_scalar=upper["scalar"][2] < 0, direct_max=float(max(check)),
                revisit_contrasts=paired(memory, 3107), refresh=metrics(fresh, z[old]),
                curves=curves(batch, y, trial, table, models)), timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="recompute without writing files")
    args = parser.parse_args()
    start = perf_counter()
    table, donors, exam, info = load()
    tic = perf_counter()
    models = fit(donors, table)
    fit_s = perf_counter() - tic
    report, seconds = evaluate(exam, table, models, info["early"]["complete"])
    result = dict(plan=LOCK, archive=ARCHIVE, title=TITLES, source=SOURCE, numpy=np.__version__,
                  seeds=list(SEEDS), coverage=info, public_payload=table.x.nbytes + table.prior.nbytes,
                  weights={k: v.tolist() for k, v in models.items()}, scores=report)
    timing = dict(arms_s=seconds, fit_s=fit_s, elapsed_s=perf_counter() - start,
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if args.verify:
        saved = json.loads(OUT.read_text())
        saved.pop("resources")
        require(saved == result, "result differs")
    else:
        OUT.write_text(json.dumps(dict(result, resources=timing), indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(verified=args.verify, coverage=info, primary=report["primary"],
                          contrasts=report["contrasts"], timing=timing), indent=2))


if __name__ == "__main__":
    main()
