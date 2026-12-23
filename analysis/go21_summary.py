"""Aggregate the Go21 audit trail by independent student, including censored first hits."""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.go21_queries import ARMS, OUT, SEEDS, save, task_order

T15 = 2.13144954556


def load(name: str, seed: int) -> dict:
    data = json.loads((OUT / f"{name}-{seed}.json").read_text())
    assert data["seed"] == seed
    return data


def passed(score: dict) -> bool:
    return min(score["invariant"], score["flip"]) >= 0.80


def first_hit(curve: list[dict]) -> int | None:
    return next((16 * i for i, score in enumerate(curve) if passed(score)), None)


def paired_pp(values: list[float]) -> list[float]:
    """Mean and two-sided 95% paired Student t interval, in percentage points."""
    assert len(values) == len(SEEDS) == 16
    mean = 100 * st.mean(values)
    radius = 100 * T15 * st.stdev(values) / math.sqrt(len(values))
    return [mean, mean - radius, mean + radius]


def learning(seed: int, arm: str) -> dict:
    record = load(f"train-{arm}", seed)
    stages, phases = record["stages"], record["phases"]
    assert len(stages) == 33 and len(phases) == 8 and arm == record["arm"]
    order = task_order(seed)
    old_ok = all(
        stage[k]["accuracy"] >= max(0.8, stages[0][k]["accuracy"] - 0.05)
        for k in "AB" for stage in stages
    )
    qualified = all(record["initial"]["qualified"])
    joint = qualified and old_ok
    tasks = {}
    for k in "CD":
        start = 4 * order.index(k)
        revisit = stages[4 * order.rindex(k)][k]
        curve = [stage[k] for stage in stages[start:start + 5]]
        hit = first_hit(curve)
        paid = 96 if hit == 64 else hit
        tasks[k] = dict(
            hit=hit,
            paid=paid,
            since_start=None if paid is None else 576 + 96 * order.index(k) + paid,
            at_16=curve[1]["all_four"],
            returned=passed(revisit),
            return_four=revisit["all_four"],
            final=passed(stages[-1][k]),
            final_four=stages[-1][k]["all_four"],
            accuracy=stages[-1][k]["accuracy"],
            no_clock=record["no_clock"][k]["all_four"],
            no_query=record["no_query"][k]["all_four"],
        )
        joint = joint and hit is not None and passed(revisit) and passed(stages[-1][k])
    main, all_steps, shadow = [], [], []
    choices, rejected, lifecycle = Counter(), Counter(), Counter()
    for p in phases:
        assert len(p["trace"]) == len(p["updates"]) == 4
        assert all(len(w["labels"]) == len(w["choices"]) == 16 for w in p["trace"])
        assert all(score["n"] == 8 for score in p["scores"]["reuse"].values())
        selected = p["selected"]
        choices[selected.split("-")[0]] += 1
        lifecycle.update(p["lifecycle"])
        all_steps.extend(p["updates"])
        if selected == "reuse":
            main.extend(p["updates"])
        else:
            chosen = p["branches"][selected]
            assert chosen["verdict"]["passed"]
            main.extend(p["updates"][:p["trial_window"]] + chosen["updates"])
        for trial in p["branches"].values():
            all_steps.extend(trial["updates"])
            shadow.extend(trial["updates"])
            rejected.update(trial["rejected_by"])
    assert len(main) == 32
    assert all(s["min_old_slack"] is None or s["min_old_slack"] >= -1.000001e-5 for s in all_steps)
    assert all(not p["floors"][p["selected"]]["violations"] for p in phases)
    macs = sum(s["meter"]["affine_macs"] for s in all_steps)
    macs += sum(p["serving_meter"]["affine_macs"] for p in phases)
    resources = record["resources"]
    return dict(
        seed=seed, **tasks, qualified=qualified, sustained=old_ok, joint=joint,
        old_initial=st.mean(stages[0][k]["accuracy"] for k in "AB"),
        old_final=st.mean(stages[-1][k]["accuracy"] for k in "AB"),
        order_flip=stages[-1]["order_flip"], order_keep=stages[-1]["order_keep"],
        accepted=sum(s["accepted"] for s in main), attempts=len(main),
        step_sum=sum(s["step_norm"] for s in main),
        active_constraints=sum(s["active_constraints"] > 0 for s in main),
        query_trials=sum(s["trials"] for s in main), query_changes=sum(s["change"] == "query" for s in main),
        query_step_sum=sum(s["query_step"] for s in main),
        angle_step_sum=sum(abs(s["rotation_radians"]) for s in main),
        shadow_windows=len(shadow), all_replay=sum(s["replay_reads"] for s in all_steps),
        trials=sum(len(p["branches"]) for p in phases), decisions=choices, rejected_by=rejected,
        lifecycle=lifecycle, affine_macs=macs, prior_macs=record["initial"]["prior_macs"],
        peak_bytes=max(p["peak_bytes"] for p in phases), normal_peak=max(s["normal_bytes"] for s in all_steps),
        parameters=resources["allocated_params"], state=resources["state"], adam=resources["adam"],
        buffers=resources["fixed_buffers"], replay=resources["replay"], anchors=resources["anchors"],
        seconds=sum(p["seconds"] for p in phases),
    )


def arena_counts(seed: int, arm: str) -> dict:
    record = load(f"games-{arm}", seed)
    assert record["arm"] == arm
    results = {}
    for mode in ("live", "frozen"):
        g = record[mode]
        assert g["games"] == len(g["series"]["games"]) == 16
        assert all(game["moves"][-2:] == [100, 100] for game in g["series"]["games"])
        assert g["feedback"] == 16 * g["updates"] + g["pending"] and not g["final_floors"]["violations"]
        assert mode == "live" or g["feedback"] == g["updates"] == 0
        results[mode] = {k: g[k] for k in (
            "games", "wins", "feedback", "updates", "accepted", "pending", "changed", "eligible",
            "sealed_semantic_hits", "sealed_semantic_count", "pass_limit", "plies", "post_hits",
            "post_old_hits", "answer_count", "answer_hits", "margin", "p95_ms",
        )}
    return results


def time_counts(values: list[int | None]) -> dict:
    return dict(
        reached=sum(x is not None for x in values),
        by_16=sum(x is not None and x <= 16 for x in values),
        histogram=Counter(str(x) if x is not None else "censored" for x in values),
        capped_mean=st.mean(64 if x is None else x for x in values),
    )


def aggregate(rows: list[dict]) -> dict:
    result = {k: sum(r[k] for r in rows) for k in (
        "qualified", "sustained", "joint", "attempts", "accepted", "active_constraints",
        "query_trials", "query_changes", "trials", "shadow_windows", "all_replay",
    )}
    for k in ("decisions", "lifecycle", "rejected_by"):
        result[k] = sum((Counter(r[k]) for r in rows), Counter())
    for k in ("old_initial", "old_final", "order_flip", "order_keep", "step_sum", "query_step_sum",
              "angle_step_sum", "affine_macs", "prior_macs", "peak_bytes", "normal_peak",
              "parameters", "state", "adam", "buffers", "replay", "anchors", "seconds"):
        result[k] = st.mean(r[k] for r in rows)
    for task in "CD":
        entries = [r[task] for r in rows]
        result[task] = dict(
            first=time_counts([a["hit"] for a in entries]),
            returned=sum(a["returned"] for a in entries), final=sum(a["final"] for a in entries),
            **{k: st.mean(a[k] for a in entries)
               for k in ("at_16", "return_four", "final_four", "accuracy", "no_clock", "no_query")},
        )
    for mode in ("live", "frozen"):
        games = [r[mode] for r in rows]
        result[mode] = {
            k: (st.mean if k in ("margin", "p95_ms") else sum)(g[k] for g in games) for k in games[0]
        }
    result["live_minus_frozen_win_pp"] = paired_pp([
        (r["live"]["wins"] - r["frozen"]["wins"]) / 16 for r in rows
    ])
    return result


def summarize() -> dict:
    inputs = [load("inputs", seed) for seed in SEEDS]
    layouts = [h for d in inputs for group in d["manifest"].values() for h in group]
    assert len(layouts) == len(set(layouts)) == sum(d["audit"]["mapped_layouts"] for d in inputs)
    assert all(d["order"] == task_order(d["seed"]) for d in inputs)
    cold = {k: time_counts([first_hit(d["scratch"][k]) for d in inputs]) for k in "CD"}
    per_seed, comparisons = {}, {}
    for arm in ARMS:
        per_seed[arm] = [dict(**learning(seed, arm), **arena_counts(seed, arm)) for seed in SEEDS]
    for a, b in (("query", "angle"), ("ring", "query"), ("dynamic", "ring"),
                 ("ring", "diagonal"), ("ring", "register"), ("ring", "gru")):
        pairs = list(zip(per_seed[a], per_seed[b]))
        metrics = {
            f"{task}_{k}": paired_pp([u[task][k] - v[task][k] for u, v in pairs])
            for task in "CD" for k in ("at_16", "return_four", "final_four")
        }
        metrics.update({k: paired_pp([u[k] - v[k] for u, v in pairs])
                        for k in ("joint", "order_flip", "old_final")})
        metrics["online_win"] = paired_pp([(u["live"]["wins"]-v["live"]["wins"])/16 for u, v in pairs])
        comparisons[f"{a}_minus_{b}"] = metrics
    return dict(
        seeds=SEEDS, external_labels_per_student=dict(prior=512, qualification=64, teaching=512, monitoring=256),
        unique_layouts=len(layouts), checked_quartets=sum(d["audit"]["checked_quartets"] for d in inputs),
        order_pairs=sum(d["audit"]["order_pairs"] for d in inputs), scratch=cold,
        by_arm={k: aggregate(rows) for k, rows in per_seed.items()}, paired_pp=comparisons, per_seed=per_seed,
    )


if __name__ == "__main__":
    save(OUT.parent / "go21_summary.json", summarize())
