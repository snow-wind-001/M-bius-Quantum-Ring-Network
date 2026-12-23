"""Post-hoc paired C/D recall interventions on exact replays of Go22 dynamic students."""

from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.go22_summary import diff_pp, load
from experiments.go22_functions import CACHE, OUT, SEEDS, old_data, report, restore, save
from mqr.studies.go22_control import Lesson, passed, transaction
from mqr.studies.go22_ring import Guard, Student, update

BRANCHES = ("wake", "off", "reset", "other")


def intervene(model: Student, key: int, row: Lesson, bank: Guard, replay: Lesson,
              exams: list[Lesson]) -> dict:
    """Clone the same pre-feedback model. No branch may monitor, select or publish."""
    slot = model.routes[key]
    other = model.routes[5 - key]
    assert model.issued == 3 and {slot, other} == {1, 2} and model.active == 0
    branches = {name: model.copy() for name in BRANCHES}
    branches["off"].routes[key] = 0
    branches["other"].routes[key] = other
    # Recreate just the returning slot in place, preserving shared query biases.
    branches["reset"].weights[slot].zero_()
    branches["reset"].theta[slot].zero_()
    result = {}
    for name, branch in branches.items():
        assert branch.resident_bytes() == model.resident_bytes()
        assert torch.equal(branch.bias, model.bias)
        assert torch.equal(bank.slack(branch), bank.slack(model))
        branch.active = branch.routes[key]
        pre = branch.evaluate(row.view)[0]
        result[name] = dict(slot=branch.active, predictions=(pre > 0).int().tolist(),
                            before=report(branch, exams))
    # All four predictions have been committed before the single shared reveal.
    for name, branch in branches.items():
        step = update(branch, row.view, row.labels, bank, (replay.view, replay.labels))
        assert step["replay"] == 4 and step["violations"] == 0 and step["slack"] >= -1e-8
        assert branch.version == model.version + int(step["accepted"])
        result[name].update(step=step, after=report(branch, exams))
    return result


def replay_seed(seed: int) -> dict:
    """Match all 32 original transaction receipts, including archived recall checks."""
    data = restore(CACHE / f"data-{seed}.pt")
    stats = load("train-dynamic", seed)
    assert data["order"] == stats["order"] and data["seed"] == seed
    model = Student("dynamic")
    warm = [update(model, batch.view, batch.labels, None) for batch in data["prior"]]
    assert warm == stats["warm"]
    bank, replay = old_data(model, data["prior"])
    assert bank.floor.tolist() == stats["floors"] and len(bank.view) == 16
    archived, returns = {}, {}
    count = 0
    for task, phase in zip(data["order"], data["stream"], strict=True):
        key = "ABCD".index(task)
        for w, row in enumerate(phase["windows"]):
            expected = stats["receipts"][count]
            offset = count % 8 * 4
            sample = replay.select(slice(offset, offset + 4))
            if w == 0 and key in archived:
                assert task not in returns and expected["wake"] and expected["operation"] == "reuse"
                forced = intervene(model, key, row, bank, sample, data["sealed"])
                assert forced["wake"]["before"] == stats["stages"][count]
                assert forced["wake"]["after"] == stats["stages"][count + 1]
                for name, published in (("wake", "reuse"), ("off", "off-0"),
                                        ("other", f"wake-{model.routes[5 - key]}")):
                    assert forced[name]["predictions"] == expected["pre"][published]
                    assert forced[name]["step"] == expected["steps"][published]["step"]
                returns[task] = dict(window=count + 1, version=model.version, branches=forced)
            model, receipt = transaction(model, row, bank, sample, phase["panels"] if w == 0 else None,
                                         archived)
            assert receipt == expected, (seed, count)
            count += 1
        if key >= 2:
            archived[key] = row.select(torch.arange(8))
    final, _, _ = restore(CACHE / f"dynamic-{seed}.pt")
    assert count == len(stats["receipts"]) == 32 and set(returns) == {"C", "D"}
    assert torch.equal(model.vector(), final.vector()) and model.routes == final.routes
    assert model.version == final.version and model.active == final.active
    return dict(seed=seed, exact_receipts=count, returns=returns)


def metrics(panel: dict, task: str) -> dict:
    """Compare the requested skill, the alternative skill and both prior skills separately."""
    current, other = panel[task], panel["D" if task == "C" else "C"]
    return dict(accuracy=current["accuracy"], quartet=current["quartet"], passed=int(passed(current)),
                other_quartet=other["quartet"], A=panel["A"]["accuracy"], B=panel["B"]["accuracy"],
                A_quartet=panel["A"]["quartet"], B_quartet=panel["B"]["quartet"])


def aggregate(rows: list[dict], tasks: str) -> dict:
    """Pool return rates, but use one paired difference per independent training seed."""
    means, pairs = {}, {}
    for name in BRANCHES:
        cases = [(task, row["returns"][task]["branches"][name]) for row in rows for task in tasks]
        steps = [case["step"] for _, case in cases]
        means[name] = dict(attempts=len(steps), accepted=sum(s["accepted"] for s in steps),
                           projected=sum(s["projected"] for s in steps),
                           violations=sum(s["violations"] for s in steps),
                           avg_step=st.mean(s["step"] for s in steps),
                           teaching_pre=sum(s["correct"] for s in steps) / (16 * len(steps)))
        pairs[name] = {}
        for when in ("before", "after"):
            fields = [metrics(case[when], task) for task, case in cases]
            means[name][when] = {k: st.mean(item[k] for item in fields) for k in fields[0]}
            pairs[name][when] = [st.mean(item["quartet"] for item in fields[i:i + len(tasks)])
                                 for i in range(0, len(fields), len(tasks))]
    delta = {
        name: {when: diff_pp([a - b for a, b in zip(pairs["wake"][when], pairs[name][when])])
               for when in ("before", "after")}
        for name in BRANCHES if name != "wake"
    }
    return dict(means=means, wake_minus_branch_quartet_pp_95=delta)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [replay_seed(seed) for seed in SEEDS]
    result = dict(
        study="Post-hoc forced recall, original dynamic trajectories unchanged",
        teaching_per_branch=16, replay_per_branch=4, monitoring_per_branch=0,
        exact_receipts=sum(row["exact_receipts"] for row in rows),
        unit="Training seed; paired t intervals average C/D returns within seed for CD",
        aggregate={tasks: aggregate(rows, tasks) for tasks in ("C", "D", "CD")},
        per_seed=rows,
    )
    save(OUT.parent / "go22_recall.json", result)
    print(result["exact_receipts"], result["aggregate"]["CD"])
