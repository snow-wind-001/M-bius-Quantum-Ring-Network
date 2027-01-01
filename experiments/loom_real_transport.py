"""E32. Post-outcome attribution and a smaller user holdout excluded from the main replay."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import resource
from time import perf_counter

import numpy as np

from analysis.loom_real_coverage import paths
from experiments.loom_real import Cohort, LOCK as FIRST, OUT, ROOT, paired, per_user, prepare
from mqr.studies.arc_real import require
from mqr.studies.loom_real import (
    FilterSpec, Student, covariance, fit_blocks, metrics, predict,
)
from mqr.studies.loom_real_transport import cross_fit, decomposition, transfer, transport

PLAN = ROOT / "analysis/loom_real_transport_plan.md"
LOCK = "c9e3edd8c94b974505618ddc2fc55ee16a52468a45f1b91d315de173ff19504c"
TARGET = ROOT / "analysis/results/loom_real_transport.json"


def development(public: np.ndarray, domain: np.ndarray, cuts: list) -> list:
    """Generate source/target pair indices in the public era without peeking at any exam."""
    valid = []
    for i, j in zip(cuts, cuts[1:]):
        # Keep user, item and clock only. Column 2 now denotes row number rather than score.
        rows = public[i:j].copy()
        rows[:, 2] = np.arange(i, j)
        group = domain[rows[:, 1]]
        pair = (rows[group == 0], rows[group == 1], -1)
        examples = []
        for d in (0, 1):
            u = paths(pair, d, 16, 8, "raw")
            if len(u) >= 3:
                examples.append((u[0][:, 2], u[1][:, 2]))
        if examples:
            valid.append(examples)
    return valid


def budgets(n: int) -> tuple[int, int]:
    """A 25% reduction means six of eight (main) or three of four (additional)."""
    require(n in (4, 8), "opportunities")
    return (3 * n // 4, n)


def forecasts(group: Cohort, spec: FilterSpec, mapping: np.ndarray, modes: tuple) -> dict:
    old = Student(spec, len(group.owner))
    for j in range(group.old_bit.shape[1]):
        old.pay(group.old_items[:, j], group.old_bit[:, j], True)
    outputs = {}
    for mode in modes:
        state = transfer(old, mode, mapping)
        scores = []
        for j in range(group.offers.shape[1]):
            state.pay(group.offers[:, j], group.ratings[:, j], False)
            if j + 1 in budgets(group.offers.shape[1]):
                scores.append(predict(spec, state.read(), group.quiz))
        outputs[mode] = np.stack(scores, axis=1)
        del state
    return outputs


def evaluate(batch: Cohort, specs: dict, maps: dict, seed: int) -> dict:
    answers = forecasts(batch, specs["title"], maps["title"],
                        ("transport", "carry", "fresh", "mean", "uncertainty", "root_mean"))
    answers["scalar"] = forecasts(batch, specs["scalar"], maps["scalar"], ("transport",))["transport"]
    answers["fresh_diagonal"] = forecasts(batch, specs["diagonal"], maps["title"], ("fresh",))["fresh"]
    path_losses = {k: metrics(v, np.broadcast_to(batch.truth[:, None], v.shape[:-1]))
                   for k, v in answers.items()}
    scores = {k: {a: per_user(b, batch.owner) for a, b in s.items()} for k, s in path_losses.items()}
    fine = {k: v["fine"][:, 0] for k, v in scores.items()}
    main = fine["transport"]
    contrasts = {k: main - v for k, v in fine.items() if k != "transport"}
    contrasts.update(full_fresh=main - scores["fresh"]["fine"][:, 1],
                     full_transport=main - scores["transport"]["fine"][:, 1])
    contrasts.update({k + "_minus_fresh": v - fine["fresh"] for k, v in fine.items()
                      if k not in ("fresh", "transport")})
    intervals = paired(contrasts, seed)
    split = {}
    for name in ("transport", "carry", "mean", "uncertainty", "root_mean"):
        movement, alignment = decomposition(answers[name][:, 0], answers["fresh"][:, 0], batch.truth)
        difference = path_losses[name]["fine"][:, 0] - path_losses["fresh"]["fine"][:, 0]
        require(np.allclose(movement - alignment, difference, atol=1.e-12, rtol=0.), "movement")
        split[name] = paired(dict(movement=per_user(movement, batch.owner),
                                  alignment=per_user(alignment, batch.owner)), seed)
    return dict(old_bits=batch.old_bit.shape[1], paid=list(budgets(batch.offers.shape[1])),
                primary=intervals["fresh"][2] < 0 and max(intervals[k][2] for k in (
                    "full_fresh", "full_transport")) < .002,
                contrasts=intervals, decomposition=split,
                scores={k: {a: v.mean(0).tolist() for a, v in s.items()} for k, s in scores.items()})


def run() -> dict:
    require(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "follow-up plan")
    first = json.loads(OUT.read_text())
    require(first["plan"] == FIRST, "primary plan")
    batch, info, moments, tables, public, domain, extra, more = prepare(with_extra=True)
    require(first["coverage"] == info, "main coverage")
    data = development(public, domain, moments.cuts)
    require(len(data) == 262 and sum(map(len, data)) == 389, "donors")
    priors, maps, specs = {}, {}, {}
    for key in ("title", "scalar"):
        x = tables[key]
        width = x.shape[1]
        blocks = fit_blocks(moments, x)[0]
        require(blocks.tolist() == first["priors"][key]["psd"], "prior")
        raw = cross_fit(x, moments, data)
        maps[key], clipped = transport(blocks, raw, width)
        priors[key] = dict(raw=raw.tolist(), admissible=clipped.tolist())
        specs[key] = FilterSpec(x, moments.probabilities, covariance(blocks, width))
        if key == "title":
            specs["diagonal"] = FilterSpec(x, moments.probabilities, covariance(blocks, width, True))
    diagnosis = evaluate(batch, specs, maps, 3220)
    for k, label in (("fresh", "fresh"), ("carry", "title"), ("fresh_diagonal", "diagonal")):
        require(np.allclose(diagnosis["scores"][k]["fine"], [first["models"][label]["means"]["fine"][k] for k in budgets(8)],
                            atol=1.e-12, rtol=0.), "reconstructed baseline")
    independent = evaluate(extra, specs, maps, 3221)
    return dict(plan=LOCK, parent=FIRST, public_people=len(data), transport=priors,
                main_reanalysis=diagnosis, extra_coverage=more, new_users=independent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tic = perf_counter()
    result = run()
    if args.verify:
        require(result == json.loads(TARGET.read_text()), "result changed")
    else:
        TARGET.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(verified=args.verify, coverage=result["extra_coverage"],
                          main=result["main_reanalysis"]["contrasts"], extra=result["new_users"]["contrasts"],
                          seconds=perf_counter() - tic, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     indent=2))
