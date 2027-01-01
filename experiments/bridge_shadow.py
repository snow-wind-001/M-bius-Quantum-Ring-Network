"""Go23/24 exploration. Fit an independent frozen fallback and delayed shadow policies."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments import go23_expansion as study
from experiments import go24_review as review
from experiments.readout_go import condition
from mqr.studies.bridge_shadow import Bank, phase
from mqr.studies.go22_control import Lesson, passed

OUTPUT = Path("analysis/results/bridge_shadow.json")
MODES = ("late", "early", "now", "frozen", "late_original")
CONTROLS = ("legacy", "legacy_original", "fixed")


def codes(batch: Lesson) -> list[int]:
    """Key-free canonical 12-bit word IDs, independent of board and event timing."""
    bits = (batch.view.signs.flatten(1) > 0).long()
    return (bits @ (1 << torch.arange(12))).tolist()


def disjoint_panels(seed: int, prior: list[Lesson], phases: list[dict],
                    rule: list[int]) -> tuple[list[dict], dict]:
    """Build an input-only split without receiving exam data or labels for selection."""
    teach = set(codes(Lesson.join(prior + [row for p in phases for row in p["windows"]])))
    used, layouts, rebuilt = set(teach), [], []
    generator = torch.Generator().manual_seed(seed + 71_000)
    for i, original in enumerate(phases):
        current = int(original["windows"][0].view.keys[0])
        panels = []
        for j, key in enumerate((current, current, 0, 1)):
            a, b = rule[2:] if key == 3 else rule[:2]
            targets = ((0, b), (1, a)) if key % 2 else ((0, a), (1, b))
            selected = []
            for attempt in range(200):
                value = 10**10 + seed*10000 + i*1000 + j*200 + attempt
                moves = study.make_batch(value, 4, targets=targets)
                view = study.observe(moves, torch.full((4,), key))
                bits = (view.signs.flatten(1) > 0).long()
                ids = (bits @ (1 << torch.arange(12))).tolist()
                if used.isdisjoint(ids):
                    used.update(ids)
                    selected.append(moves)
                if len(selected) == 4:
                    break
            if len(selected) != 4:
                raise RuntimeError("Could not draw four unused monitor quartets")
            moves = torch.cat(selected)
            layouts.extend(study.verify(moves, targets, sealed=False)["layouts"])
            delay = torch.randint(16, (4,), generator=generator).repeat_interleave(4)
            view = study.observe(moves, torch.full((16,), key), delay)
            x, y = view.signs[:, 0, a], view.signs[:, 1, b]
            labels = x * y if key == 3 else -x if key == 2 else x
            panels.append(Lesson(view, labels))
        rebuilt.append(dict(original, panels=panels))
    assert len(set(layouts)) == len(layouts) == 128 and len(used - teach) == 512
    return rebuilt, dict(teach=teach, monitor=used-teach, layouts=layouts)


def grade(stages: list[dict], order: str) -> dict:
    """Offline only. Compare pre-phase with end-of-phase and retain every failure."""
    assert len(stages) == 33
    retained = all(row[k]["accuracy"] >= max(.8, stages[0][k]["accuracy"] - .05)
                   for row in stages for k in "AB")
    qualified = all(passed(stages[0][k]) for k in "AB")
    gains, skills = [], {}
    for key in "CD":
        i, j = 4*order.index(key), 4*order.rindex(key)
        before, end = stages[i], stages[i+4]
        gains.append(end[key]["accuracy"] - before[key]["accuracy"] - mean(
            max(0., before[k]["accuracy"] - end[k]["accuracy"]) for k in "AB"))
        n = next((16*t for t in range(5) if passed(stages[i+t][key])), None)
        skills[key] = dict(n80=n, first=passed(stages[i+1][key]), by64=n is not None,
                           at64=passed(end[key]), returned=passed(stages[j][key]),
                           final=passed(stages[-1][key]))
    success = qualified and retained and all(v["by64"] and v["returned"] and v["final"]
                                             for v in skills.values())
    worst = min(row[k]["accuracy"] for row in stages for k in "AB")
    return dict(joint=success, retained=retained, qualified=qualified, old=worst, net=mean(gains),
                forgetting=max(stages[0][k]["accuracy"]-row[k]["accuracy"]
                               for row in stages for k in "AB"), **skills)


def adapt(prior: list[Lesson], stream: list[dict], mode: str) -> tuple[list[Bank], list[dict]]:
    """The training loop is deliberately given no exam set or label dictionary."""
    model = Bank()
    for row in prior:
        study.update(model, row.view, row.labels, None)
    guard, replay = study.old_data(model, prior)
    assert len(guard.floor) == 16
    states, log, archive = [model], [], {}
    for i, batch in enumerate(stream):
        start = i % 2 * 16
        memory = [replay.select(slice(k, k+4)) for k in range(start, start+16, 4)]
        path, receipt = phase(states[-1], batch["windows"], batch["panels"], guard, memory,
                              archive, mode)
        if receipt["published"] == "frozen":
            assert all(m is states[-1] for m in path)
        elif receipt["key"] >= 2:
            archive[receipt["key"]] = batch["windows"][-1].select(slice(0, 8))
        states.extend(path)
        log.append(receipt)
    return states, log


def compact(receipts: list[dict]) -> dict:
    """Retain all admission checks, counts, gains and branch path costs."""
    reports = []
    for r in receipts:
        branches = {}
        for name, branch in r["branches"].items():
            steps = branch["steps"]
            branches[name] = dict(checks=branch["checks"], net=branch.get("net"),
                                  n=len(steps), accepted=sum(t["accepted"] for t in steps),
                                  projected=sum(t["projected"] for t in steps),
                                  length=sum(t["step"] for t in steps))
        reports.append(dict(key=r["key"], selected=r["selected"], published=r["published"],
                            branches=branches, hits=r["hits"], terms=r["terms"],
                            pre=["".join(map(str, p)) for p in r["predictions"]]))
    all_steps = [v for r in reports for v in r["branches"].values()]
    chosen = [r["branches"][r["published"]] for r in reports if r["published"] != "frozen"]
    totals = {k: sum(r["terms"][k] for r in receipts) for k in receipts[0]["terms"]}
    return dict(phases=reports, attempts=sum(s["n"] for s in all_steps),
                accepted=sum(s["accepted"] for s in all_steps),
                selected_steps=sum(s["accepted"] for s in chosen),
                length=sum(s["length"] for s in chosen), hits=sum(r["hits"] for r in receipts),
                labels=640 + sum(r["monitors"] for r in receipts),
                peak=max(r["peak"] for r in receipts), responses=sum(totals.values()),
                prediction_ms=sum(r["prediction_ms"] for r in receipts),
                adaptation_ms=sum(r["adaptation_ms"] for r in receipts), **totals)


def run(seed: int) -> dict:
    """One old stream, paired across every comparison without changing archived data."""
    torch.set_num_threads(1)
    source = study.stream(seed)
    original, schedule = condition(source, "balanced")
    saved = review.load_run(review.OUT, seed)
    assert schedule == {k: saved["schedules"]["balanced"][k]["row_indices"] for k in "CD"}
    assert source["checked_layouts"] == review.load_run(study.OUT, seed)["layouts"]
    old = saved["runs"]["balanced"]
    rebuilt, split = disjoint_panels(seed, source["prior"], original["stream"], source["rule"])
    order = source["order"]
    fitted = {mode: adapt(source["prior"], original["stream"] if mode == "late_original" else rebuilt,
                          "late" if mode == "late_original" else mode) for mode in MODES}
    # The historical control computes grades internally, without feeding them to transaction().
    legacy = study.fit("combined", dict(original, stream=rebuilt))
    exam = source["sealed"]
    exam_ids = codes(Lesson.join(exam))
    assert set(split["layouts"]).isdisjoint(source["checked_layouts"])
    overlap = {k: sum(word in split[k] for word in exam_ids) for k in ("teach", "monitor")}
    overlap["physical"] = 0
    rows = {}
    for mode, (states, log) in fitted.items():
        stages = [study.report(m, exam) for m in states]
        rows[mode] = dict(**grade(stages, order), **compact(log),
                          parameters=len(states[-1].vector()), nrings=len(states[-1].theta))
        rows[mode]["frozen_prediction_cost"] = rows[mode]["live"]
    for mode, ref in (("legacy", legacy), ("legacy_original", old["combined"]), ("fixed", old["fixed"])):
        info = ref["result"]
        rows[mode] = dict(**grade(ref["grades"], order), hits=info["hits"], labels=info["labels"],
                          parameters=info["parameters"], responses=info["cost"],
                          attempts=info["attempted"]["attempts"],
                          accepted=info["attempted"]["accepted"],
                          selected_steps=info["selected"]["accepted"],
                          length=info["selected"]["length"])
        assert rows[mode]["joint"] == info["joint"]
    return dict(seed=seed, order=order, overlap=overlap, runs=rows)


def summarize(records: list[dict]) -> dict:
    """Compute paired seed effects. No observations are recycled as independent units."""
    rng = np.random.default_rng(24137)
    strata = [[i for i, r in enumerate(records) if r["order"] == order]
              for order in ("CDACBDBA", "DCBDACAB")]
    assert len(strata[0]) == len(strata[1]) == 16
    ids = np.hstack([rng.choice(s, size=(10000, len(s))) for s in strata])

    def interval(values):
        x = np.asarray(values, dtype=float)
        return [float(x.mean()), *np.quantile(x[ids].mean(1), [.025, .975]).tolist()]

    table, paired = {}, {}
    for mode in MODES + CONTROLS:
        rows = [r["runs"][mode] for r in records]
        result = {k: sum(x[k] for x in rows) for k in ("joint", "qualified", "retained")}
        result["mean"] = {k: mean(x[k] for x in rows)
                          for k, value in rows[0].items() if type(value) in (int, float)}
        result["net_ci"] = interval([x["net"] for x in rows])
        for key in "CD":
            result[key] = {k: sum(x[key][k] for x in rows)
                           for k in ("first", "by64", "at64", "returned", "final")}
            result[key]["n80"] = dict(Counter(str(x[key]["n80"]) for x in rows))
            if mode in MODES:
                result[key]["published"] = dict(Counter(x["phases"][r["order"].index(key)]["published"]
                                                       for r, x in zip(records, rows)))
        table[mode] = result
        if mode != "late":
            paired[mode] = {k: interval([float(r["runs"]["late"][k])-float(r["runs"][mode][k])
                                         for r in records]) for k in ("joint", "old", "net", "hits", "responses")}
    return dict(summary=table, late_minus=paired,
                overlap={k: sum(r["overlap"][k] for r in records) for k in records[0]["overlap"]},
                records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled for the stream audit")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = summarize(list(pool.map(run, review.SEEDS)))
    OUTPUT.write_text(json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n")
    for method, summary in results["summary"].items():
        print(method, summary["joint"], summary["mean"]["hits"], summary["net_ci"])
