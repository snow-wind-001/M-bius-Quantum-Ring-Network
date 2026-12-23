"""Post-hoc anchor selection diagnostic on the existing cohort-II opposite streams.

From the experiment root use PYTHONPATH=. python3 artifact/anchor_control.py
(adjust the script path for the repository). The first 16 predictions are
committed before the new teaching labels enter any selection calculation.
Post-hoc evaluation uses all canonical inputs, never feeding them to learning
except in the explicitly rule-informed oracle.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from experiments import go22_functions as task
from cube_audit import OLD, VIEW

DEST = Path(__file__).resolve().parent / "results"
CONDITIONS = ("current", "random_prior", "worst_prior", "worst_oracle")
METRICS = ("old_min", "cube_min", "online", "final_CD", "step_sum", "slack_violations",
           "accepted", "active", "rejected", "halved", "failed_kkt", "joint")


def canonical_ids(view: task.View) -> list[int]:
    """Ignore the public key to exclude even cross-key sign duplicates."""
    return ((view.signs.flatten(1) > 0).long() @ (2 ** torch.arange(11, -1, -1))).tolist()


def select(which: str, data: dict, model: task.Student, original: task.Guard,
           first: task.Lesson, replay: task.Lesson) -> tuple[task.Guard, dict]:
    """Choose eight more inputs per key. Freeze the 35% floors at the prior model."""
    if which == "current":
        return original, dict(extra_terms=0, selected=[])
    seed = data["seed"]
    all_prior = task.Lesson.join(data["prior"])
    # Remove old anchors and *all* replay examples by canonical ID, not row index.
    _, all_replay = task.old_data(model, data["prior"])
    excluded = set(canonical_ids(original.view) + canonical_ids(all_replay.view))
    if which == "worst_oracle":
        pool = task.Lesson(VIEW.select(slice(8192)), OLD.repeat(2))
    else:
        pool = all_prior
    ids = canonical_ids(pool.view)
    terms = 0
    if which == "random_prior":
        gen = torch.Generator().manual_seed(10_000_000 + seed)
        ranking = torch.randperm(len(ids), generator=gen).tolist()
    else:
        # Same proximal proposal as "mixed", including the path-weighted penalty.
        candidate = model.copy()
        candidate.arm = "mixed_free"
        step = task.update(candidate, first.view, first.labels, original,
                           (replay.view, replay.labels))
        assert step["accepted"] and not step["projected"]
        pre, _, t0 = model.evaluate(pool.view)
        post, _, t1 = candidate.evaluate(pool.view)
        terms = t0 + t1 + step["terms"]
        slack = (post - .35 * pre) * pool.labels
        ranking = sorted(range(len(ids)), key=lambda j: float(slack[j]))
    chosen, counts = [], [0, 0]
    for j in ranking:
        k = int(pool.view.keys[j])
        if counts[k] >= 8 or ids[j] in excluded:
            continue
        chosen.append(j)
        counts[k] += 1
        excluded.add(ids[j])
        if len(chosen) == 16:
            break
    assert counts == [8, 8]
    more = pool.select(chosen)
    value, _, costs = model.evaluate(more.view)
    floor = .35 * value * more.labels
    assert (floor > 0).all()
    bank = replace(original, view=task.View.combine([original.view, more.view]),
                   y=torch.cat([original.y, more.labels]),
                   floor=torch.cat([original.floor, floor]))
    return bank, dict(extra_terms=terms+costs, pool_rows=len(ids), selected=[
        dict(key=int(pool.view.keys[j]), sign_id=ids[j], floor=float(f))
        for j, f in zip(chosen, floor)])


def run(data: dict, which: str) -> dict:
    """Use unchanged learner transaction, selection timing and replay schedule."""
    records, snapshots, extra = [], [], {}
    step = task.transaction

    def window(model, row, guard, replay, monitors, archived):
        if not records:
            # The anchor bank cannot affect the score issued by this fixed route.
            predictions = (model.evaluate(row.view)[0] > 0).int().tolist()
            bank, meta = select(which, data, model, guard, row, replay)
            extra.update(bank=bank, meta=meta)
            snapshots.append(model.copy())
        new, item = step(model, row, extra["bank"], replay, monitors, archived)
        if not records:
            assert predictions == item["pre"]["reuse"]
        assert item["operation"] == "reuse" and len(item["steps"]) == 1
        assert extra["bank"].slack(new).min() >= -1e-8
        records.append(item)
        snapshots.append(new.copy())
        return new, item

    with patch.object(task, "transaction", window):
        info = task.train("mixed", data, angle=math.pi/4, balanced=True)[0]
    if which == "current":
        log = task.OUT.parent / "go22_followup" / f'opposite-current-{data["seed"]}.json'
        prior = json.loads(log.read_text())["train"]
        for field, val in info.items():
            assert field == "seconds" or prior[field] == val, field
    assert len(records) == 32 and len(snapshots) == 33
    # This assessment is separate from training and receives no extra labels.
    old = VIEW.select(slice(8192))
    scores = torch.stack([m.evaluate(old)[0] for m in snapshots]).reshape(33, 2, 4096)
    slack = ((scores - .35*scores[:1])*OLD).flatten(1).amin(1)
    rates = ((scores > 0) == (OLD > 0)).double().mean(-1)
    stages = info["stages"]
    held = all(st[k]["accuracy"] >= max(.8, stages[0][k]["accuracy"]-.05)
               for st in stages for k in "AB")
    acquired = all(any(task.passed(stages[4*info["order"].index(k)+j][k]) for j in range(5))
                   and task.passed(stages[4*info["order"].rindex(k)][k])
                   and task.passed(stages[-1][k]) for k in "CD")
    assert all(task.passed(stages[0][k]) for k in "AB") and len(info["floors"]) == 16
    steps = [r["steps"]["reuse"]["step"] for r in records]
    metrics = dict(old_min=min(st[k]["accuracy"] for st in stages for k in "AB"),
                   cube_min=float(rates.min()), slack_violations=int((slack < -1e-8).sum()),
                   online=sum(s["correct"] for s in steps)/512,
                   final_CD=mean(stages[-1][k]["quartet"] for k in "CD"),
                   joint=int(held and acquired), retained=int(held), acquired=int(acquired),
                   accepted=sum(s["accepted"] for s in steps),
                   rejected=sum(not s["accepted"] for s in steps),
                   active=sum(s["projected"] for s in steps),
                   halved=sum(s["backtracks"] > 0 for s in steps),
                   failed_kkt=sum(not s["converged"] for s in steps),
                   step_sum=sum(s["step"] for s in steps),
                   max_normal_bytes=max(s["normal_bytes"] for s in steps),
                   update_terms=sum(r["terms"] for r in records),
                   extra_terms=extra["meta"]["extra_terms"])
    return dict(seed=data["seed"], order=data["order"], metrics=metrics, choice=extra["meta"],
                full_slack=slack.tolist(), full_accuracy=rates.tolist(), steps=steps,
                predictions=[r["pre"]["reuse"] for r in records],
                sealed=[[st[k]["accuracy"] for k in "AB"] +
                        [st[k][name] for k in "CD" for name in ("both_0", "both_1", "quartet")]
                        for st in stages])


def aggregate(rows: list[dict]) -> dict:
    totals = {"accepted", "rejected", "active", "halved", "failed_kkt", "joint", "slack_violations",
              "acquired", "retained"}
    return {name: (sum if name in totals else mean)(row["metrics"][name] for row in rows)
            for name in rows[0]["metrics"]}


def comparisons(arms: dict) -> dict:
    """Percentile intervals resampling eight paired differences per order."""
    gen = torch.Generator().manual_seed(530021)
    index = torch.randint(8, (20000, 2, 8), generator=gen)*2 + torch.arange(2)[None, :, None]
    result = {}
    for method, control in (("random_prior", "current"), ("worst_prior", "random_prior"),
                            ("worst_oracle", "worst_prior"), ("worst_oracle", "current")):
        out = {}
        for metric in METRICS:
            diff = torch.tensor([a["metrics"][metric]-b["metrics"][metric]
                                 for a, b in zip(arms[method], arms[control])], dtype=torch.float64)
            dist = diff[index].mean((1, 2)).sort().values
            out[metric] = [float(diff.mean()), float(dist[499]), float(dist[19499])]
        result[method + "_minus_" + control] = out
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    arms = {k: [] for k in CONDITIONS}
    for seed in range(10301, 10332, 2):
        stream = task.prepare(seed, reverse=True, audit=False)
        for name in arms:
            arms[name].append(run(stream, name))
        ref = arms["current"][-1]
        assert all(v[-1]["predictions"][0] == ref["predictions"][0] for v in arms.values())
    summary = {k: aggregate(v) for k, v in arms.items()}
    result = dict(protocol="One-time addition after committing the first 16 predictions. "
                  "Sixteen extra anchors, eight per old key, excluding all original anchor and "
                  "replay sign IDs. Ranking uses candidate slack under the first unprotected step. "
                  "Prior methods reuse old labels. Oracle has rule-based labels for every sign input. "
                  "Selection terms exclude bookkeeping. This diagnostic is outside published run totals.",
                  sealed_columns=["A","B","C0","C1","C_quartet","D0","D1","D_quartet"],
                  summaries=summary, contrasts=comparisons(arms), rows=arms)
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / "anchor_control.json").write_text(json.dumps(result, separators=(",", ":"))+"\n")
    print(json.dumps(summary, indent=2))
