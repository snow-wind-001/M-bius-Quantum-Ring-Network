"""Secondary paired controls for the mechanism behind coupled-ring interference."""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.go22_summary import diff_pp, load
from experiments.go22_functions import CACHE, OUT, SEEDS, old_data, passed, report, restore, save
from mqr.studies.go22_control import transaction
from mqr.studies.go22_ring import Student, update


def replay(seed: int, data: dict, arm: str, mode: str) -> dict:
    student = Student(arm)
    for lesson in data["prior"]:
        update(student, lesson.view, lesson.labels, None)
    bank, past = old_data(student, data["prior"])
    init = student.evaluate(bank.view, jac=True)[1]
    bank = replace(bank, initial_jacobian=init if mode == "initial" else None,
                   readout_only=mode == "output", weight_by_link=mode == "weighted")
    original = load("train-" + arm, seed)
    stages = [report(student, data["sealed"])]
    steps = []
    for phase in data["stream"]:
        for i, lesson in enumerate(phase["windows"]):
            t = len(steps)
            a = (t % 8) * 4
            student, receipt = transaction(student, lesson, bank, past.select(slice(a, a+4)),
                                           phase["panels"] if not i else None)
            if mode == "current":
                assert receipt == original["receipts"][t]
            stages.append(report(student, data["sealed"]))
            steps.append(receipt["steps"]["reuse"]["step"])
    if mode == "current":
        assert stages == original["stages"]
    old_worst = min(s[k]["accuracy"] for k in "AB" for s in stages)
    retained = all(s[k]["accuracy"] >= max(.8, stages[0][k]["accuracy"] - .05)
                   for s in stages for k in "AB")
    success = []
    for k in "CD":
        first, back = 4 * data["order"].index(k), 4 * data["order"].rindex(k)
        success.append(any(passed(s[k]) for s in stages[first:first+5]) and
                       passed(stages[back][k]) and passed(stages[-1][k]))
    assert len(bank.view) == 16 and all(passed(stages[0][k]) for k in "AB")
    return dict(seed=seed, retained=retained, old_worst=old_worst, joint=retained and all(success),
                accepted=sum(t["accepted"] for t in steps), active=sum(t["projected"] for t in steps),
                prequential=sum(t["correct"] for t in steps) / 512,
                step_sum=sum(t["step"] for t in steps),
                violations=sum(bool(t["violations"]) for t in steps))


def probe(seed: int) -> dict:
    torch.set_num_threads(1)
    data = restore(CACHE / f"data-{seed}.pt")
    result = {}
    for arm in ("mixed_free", "mixed_veto", "mixed"):
        for mode in (("current", "weighted", "initial", "output") if arm == "mixed" else
                     ("current", "weighted")):
            result[arm + "_" + mode] = replay(seed, data, arm, mode)
    return result


def summarize(rows: list[dict]) -> dict:
    import statistics as st

    stats = {}
    for arm in rows[0]:
        stats[arm] = {k: (st.mean if k in ("prequential", "step_sum", "old_worst") else sum)(
            x[arm][k] for x in rows) for k in rows[0][arm] if k != "seed"}
    pairs = {}
    for other in ("mixed_initial", "mixed_output", "mixed_weighted"):
        pairs[other] = {k: diff_pp([x["mixed_current"][k] - x[other][k] for x in rows])
                        for k in ("joint", "retained", "prequential", "old_worst")}
    return dict(aggregates=stats, current_minus_control_pp=pairs, per_seed=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(max_workers=parser.parse_args().workers) as pool:
        results = list(pool.map(probe, SEEDS))
    save(OUT.parent / "go22_conflict.json", summarize(results))
