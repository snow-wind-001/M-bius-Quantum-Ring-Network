"""E31 exploratory later-window study on new movies for existing users only."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import resource
from time import perf_counter

import numpy as np

from experiments.arc_real import LOCK, OUT, ROOT, load, metrics, paired, partitions, source
from mqr.studies.arc_real import Batch, BLOCKS, Catalog, bits, fit, require
from mqr.studies.arc_real_return import archive, deploy, fit_gain, fit_prior, revisit

PLAN = ROOT / "analysis/arc_real_return_plan.md"
HASH = "c8ded70db578580316999df26b3c5c012be88d2cd37017a226ad05f942d51370"
TARGET = ROOT / "analysis/results/arc_real_return.json"
POSITIONS = {"last": slice(2, 8), "first": slice(0, 6), "full": slice(0, 8), "none": slice(0, 0)}
POLICIES = {
    "innovation": ("all", "last", "correct"),
    "fresh": ("all", "last", "fresh"),
    "full_innovation": ("all", "full", "correct"),
    "full_fresh": ("all", "full", "fresh"),
    "scalar": ("scalar", "last", "correct"),
    "no_title": ("no_title", "last", "correct"),
    "first": ("all", "first", "correct"),
    "first_fresh": ("all", "first", "fresh"),
    "static": ("all", "last", "static"),
    "before": ("all", "none", "correct"),
    "public": ("all", "none", "fresh"),
}


def later(users: list, parent: Batch, seed: int) -> tuple[Batch, np.ndarray, dict]:
    """Start after the last first-cycle revisit timestamp, under the original outer fence."""
    last = {int(row[0, 0, 0]): int(row[-1, -1, 3]) for row in parent.revisit}
    residual = [u[u[:, 3] > last[u[0, 0]]] for u in users if u[0, 0] in last]
    batch, coverage = Batch.make(residual, seed)
    ids = batch.teaching[:, 0, 0, 0]
    lookup = {int(x): i for i, x in enumerate(parent.teaching[:, 0, 0, 0])}
    index = np.array([lookup[x] for x in ids])
    source_idx = {int(row[0, 0, 0]): i for i, row in enumerate(parent.revisit)}
    revisit_idx = np.array([source_idx[x] for x in ids])
    prior = np.concatenate((parent.teaching[index], parent.exam[index], parent.revisit[revisit_idx]), axis=2)
    current = np.concatenate((batch.teaching, batch.exam), axis=2)
    require(np.all(prior[..., 3].max((1, 2)) < current[..., 3].min((1, 2))), "cycle overlap")
    for rows in (np.concatenate((prior, current), axis=2),
                 np.concatenate((prior[batch.index], batch.revisit), axis=2)):
        items = rows[..., 1].reshape(len(rows), -1)
        require(np.all(np.diff(np.sort(items, axis=1), axis=1) > 0), "repeated films")
    return batch, index, coverage


def continuation(donor: Batch, test: Batch) -> tuple:
    records, _ = source()
    _, dev, held = partitions(records)
    cut = sorted(u[0, 3] for u in held)[920]
    early = [u[u[:, 3] < cut] for u in held if u[0, 3] < cut]
    late = [u for u in held if u[0, 3] >= cut]
    learn, di, fit_info = later(dev, donor, 3111)
    a, ai, info_a = later(early, test, 3112)
    b, bi, info_b = later(late, test, 3113)
    both = Batch(*(np.concatenate([getattr(a, key), getattr(b, key) + (len(ai) if key == "index" else 0)])
                   for key in Batch.__dataclass_fields__))
    return learn, di, both, np.r_[ai, bi], dict(donor=fit_info, early=info_a, late=info_b)


def assessment(test: Batch, table: Catalog, history: np.ndarray, sealed: np.ndarray, priors: dict,
               gains: dict, early: int) -> tuple[dict, dict]:
    forecasts = {}
    timing = {}
    for name, (key, positions, mode) in POLICIES.items():
        start = perf_counter()
        forecasts[name] = deploy(test, table, history, priors[key], gains[key][positions],
                                 POSITIONS[positions], mode)
        timing[name] = perf_counter() - start
    frozen = revisit(test, table, sealed)
    quiz = np.stack([bits(test.exam[:, j], t) for j, t in enumerate(test.task.T)], axis=1)
    later_quiz = np.stack([bits(test.revisit[:, j], t) for j, t in enumerate(test.order.T)], axis=1)
    by_arm, loss, recall = {}, {}, {}
    for name, (prediction, follow) in forecasts.items():
        k = len(range(8)[POSITIONS[POLICIES[name][1]]])
        by_arm[name] = dict(paid_per_course=k, mean=metrics(prediction, quiz),
                            by_course=[metrics(prediction[:, j], quiz[:, j]) for j in range(4)],
                            revisit=metrics(follow, later_quiz))
        loss[name] = np.square(prediction - quiz).mean((1, 2))
        recall[name] = np.square(follow - later_quiz).mean((1, 2))
    recall["old_snapshot"] = np.square(frozen - later_quiz).mean((1, 2))
    contrasts = {k: loss["innovation"] - v for k, v in loss.items() if k != "innovation"}
    contrasts.update(before_minus_public=loss["before"] - loss["public"],
                     first_minus_first_fresh=loss["first"] - loss["first_fresh"],
                     fresh_minus_first_fresh=loss["fresh"] - loss["first_fresh"])
    comparisons = {}
    for i, (name, sel) in enumerate((("pooled", slice(None)), ("early", slice(early)), ("late", slice(early, None)))):
        comparisons[name] = paired({k: v[sel] for k, v in contrasts.items()}, 3114 + i)
    contrast = comparisons["pooled"]
    primary = contrast["fresh"][2] < 0 and max(contrast[k][2] for k in ("full_fresh", "full_innovation")) < .002
    checks = paired({k: recall["innovation"] - v for k, v in recall.items() if k != "innovation"}, 3117)
    return dict(n=len(quiz), returners=len(frozen), arms=by_arm, contrasts=comparisons,
                primary=primary, beats_scalar=contrast["scalar"][2] < 0,
                old_snapshot=metrics(frozen, later_quiz), revisit_contrasts=checks), timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    require(sha256(PLAN.read_bytes()).hexdigest() == HASH, "follow-up plan")
    catalog, donor, held, _ = load()
    require(all((np.linalg.norm(catalog.x[:, b], axis=1) <= 1 + 1.e-12).all() for b in BLOCKS), "block norm")
    weights = fit(donor, catalog)["all"]
    parent = json.loads(OUT.read_text())
    require(parent["plan"] == LOCK and parent["weights"]["all"] == weights.tolist(), "reconstructed policy")
    learn, di, test, ids, coverage = continuation(donor, held)
    old = archive(donor, catalog, weights)[0][di]
    past, snapshots = (a[ids] for a in archive(held, catalog, weights))
    priors, gains = {}, {}
    for k in ("all", "scalar", "no_title"):
        priors[k] = fit_prior(learn, old, catalog, k)
        gains[k] = {s: fit_gain(donor, catalog, k, p) for s, p in POSITIONS.items() if s != "none"}
        gains[k]["none"] = np.zeros((4, 4))
    scores, timing = assessment(test, catalog, past, snapshots, priors, gains, coverage["early"]["complete"])
    result = dict(plan=HASH, parent=LOCK, coverage=coverage, scores=scores, numpy=np.__version__,
                  gains={k: {s: v.tolist() for s, v in g.items()} for k, g in gains.items()},
                  weights={k: v.tolist() for k, v in priors.items()})
    usage = dict(elapsed_s=perf_counter() - start, arms_s=timing, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if args.verify:
        saved = json.loads(TARGET.read_text())
        saved.pop("resources")
        require(saved == result, "discrepancy")
    else:
        TARGET.write_text(json.dumps(dict(result, resources=usage), indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(coverage=coverage, primary=scores["primary"], contrasts=scores["contrasts"],
                          resources=usage, verified=args.verify), indent=2))


if __name__ == "__main__":
    main()
