"""E31 post-outcome checks. Aggregate statistics only, no changes to either deployment."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import resource

import numpy as np

from experiments.arc_real import ROOT, attainment, load, paired
from experiments.arc_real_return import TARGET, continuation
from mqr.studies.arc_real import (
    Batch, Catalog, COSTS, bits, design, fit, require, trajectory,
)
from mqr.studies.arc_real_return import archive, by_task, deploy, fit_gain, fit_prior

PLAN = ROOT / "analysis/arc_real_check_plan.md"
LOCK = "023c08570017c965a6647f72c9b41a662938ac9f0acc47a42a2c61c8c410cf82"
OUT = ROOT / "analysis/results/arc_real_check.json"


def fit_restricted(batch: Batch, history: np.ndarray, catalog: Catalog, same: bool) -> np.ndarray:
    """Refit the prior on donor users with only one target or all except the target."""
    exams = by_task(batch.exam, batch.task)
    weights = np.zeros((4, 16))
    for t in range(4):
        keep = (np.arange(16) // 4 == t) == same
        i = exams[:, t, :, 1]
        h = design(history, catalog.x[i]).reshape(-1, 16)[:, keep]
        y = (bits(exams[:, t], np.full(len(exams), t)) - catalog.prior[i, t]).ravel()
        weights[t, keep] = np.linalg.solve(h.T @ h + i.shape[1] * np.eye(keep.sum()), h.T @ y)
    return weights.reshape(4, 4, 4)


def gap(x: np.ndarray) -> dict:
    require(x.min() > 0, "noncausal intervals")
    return dict(n=x.size, seconds=np.quantile(x, [0, .25, .5, .75, 1]).tolist(),
                at_least_24h=int(np.sum(x >= 86400)))


def check() -> dict:
    catalog, donor, held, _ = load()
    weights = fit(donor, catalog)
    y = np.stack([bits(held.exam[:, i], t) for i, t in enumerate(held.task.T)], axis=1)
    losses = []
    for key in ("all", "fresh"):
        p, _ = trajectory(held, catalog, weights[key])
        losses.append(np.square(p[:, 1:] - y[:, 1:, None]).mean((1, 3)))
    first = paired({str(k): (losses[0] - losses[1])[:, i] for i, k in enumerate(COSTS)}, 3118)
    learn, di, test, ids, _ = continuation(donor, held)
    past = archive(donor, catalog, weights["all"])[0][di]
    history = archive(held, catalog, weights["all"])[0][ids]
    prior = fit_prior(learn, past, catalog, "all")
    score = np.stack([bits(test.exam[:, i], t) for i, t in enumerate(test.task.T)], axis=1)
    gain = fit_gain(donor, catalog, "all", slice(2, 8))
    guesses = {}
    curve = {"correct": [], "fresh": []}
    for k in COSTS:
        position = slice(8 - k, 8)
        g = fit_gain(donor, catalog, "all", position) if k else np.zeros_like(gain)
        for mode in ("correct", "fresh"):
            p, _ = deploy(test, catalog, history, prior, g, position, mode)
            curve[mode].append(((p >= .5) == score).mean(2).ravel())
            if k in (6, 8):
                guesses[mode + str(k)] = p
    for key, w, mode in (
        ("static", prior, "static"),
        ("attenuated", prior * (1 - 6 * gain[:, :1, None]), "static"),
        ("same", fit_restricted(learn, past, catalog, True), "correct"),
        ("cross", fit_restricted(learn, past, catalog, False), "correct"),
    ):
        guesses[key] = deploy(test, catalog, history, w, gain, slice(2, 8), mode)[0]
    loss = {k: np.square(v - score).mean((1, 2)) for k, v in guesses.items()}
    accuracy = {k: ((v >= .5) == score).mean((1, 2)) for k, v in guesses.items()}
    saved = json.loads(TARGET.read_text())["scores"]
    for k, arm in (("correct6", "innovation"), ("fresh6", "fresh"), ("correct8", "full_innovation"),
                   ("fresh8", "full_fresh"), ("static", "static")):
        require(abs(saved["arms"][arm]["mean"]["brier"] - loss[k].mean()) < 1.e-12, arm)
    probes = {k: loss["correct6"] - v for k, v in loss.items() if k != "correct6"}
    probes.update(same_minus_fresh=loss["same"] - loss["fresh6"],
                  cross_minus_fresh=loss["cross"] - loss["fresh6"],
                  attenuated_minus_static=loss["attenuated"] - loss["static"])
    acc = {k: accuracy["correct6"] - v for k, v in accuracy.items() if k != "correct6"}
    learn_curve = np.stack(curve["correct"], axis=1)
    fresh_curve = np.stack(curve["fresh"], axis=1)
    common = (learn_curve[:, 0] < .8) & (fresh_curve[:, 0] < .8)
    a = held.revisit[np.searchsorted(held.index, ids), -1, -1, 3]
    b = held.teaching[ids, -1, 5, 3]
    t = test.teaching[:, 0, 0, 3]
    return dict(first=first, paired_brier=paired(probes, 3119), paired_accuracy=paired(acc, 3120),
                brier={k: float(v.mean()) for k, v in loss.items()},
                transfer=attainment(learn_curve), fresh=attainment(fresh_curve),
                below=dict(transfer=attainment(learn_curve[common]), fresh=attainment(fresh_curve[common])),
                first_cycle_last_revisit_to_next=gap(t - a), last_paid_to_next=gap(t - b),
                last_paid_to_exam=gap(test.exam[:, :, 0, 3] - test.teaching[:, :, -1, 3]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    require(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "plan")
    result = dict(plan=LOCK, checks=check())
    if args.verify:
        require(result == json.loads(OUT.read_text()), "mismatch")
    else:
        OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    print("peak_kib", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "verified", args.verify)


if __name__ == "__main__":
    main()
