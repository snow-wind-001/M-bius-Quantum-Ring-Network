"""E1a. Audit the saved online histories and calculate stream-paired intervals."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from statistics import mean

import numpy as np

from experiments import readout_go as trial
from experiments import go24_review as review

ORDERS = ("CDACBDBA", "DCBDACAB")
EVENTS = ("joint", "qualified", "retained", "D_growth", "D_panel_pass",
          "D_growth_only_on_return", "first_breach_in_first_D",
          "C_first", "C_by64", "C_at64", "C_return", "C_final",
          "D_first", "D_by64", "D_at64", "D_return", "D_final")
MEASURES = ("hits", "online", "old", "forgetting", "labels", "cost", "parameters",
            "peak", "selected_steps", "selected_accepted", "selected_length", "all_steps",
            "all_accepted", "all_length", "growths", "C_first_score", "D_first_score",
            "C_at64_score", "D_at64_score")
N80 = ("0", "16", "32", "48", "64", "unreached")


def metrics(row: dict, order: str) -> dict:
    """Summarize one 32-window path. Retain every unreached new task."""
    res, gs, log = row["result"], row["grades"], row["decisions"]
    assert len(gs) == 33 and len(log) == 32
    assert sum(r["terms"] for r in log) == res["cost"]
    assert sum(int(p == y) for r in log for p, y in zip(r["pre"]["reuse"], r["labels"])) == res["hits"]
    m = {k: res[k] for k in ("joint", "qualified", "retained", "hits", "old",
                              "labels", "cost", "parameters")}
    m["online"] = res["hits"] / 512
    m["peak"] = max(d["peak"] for d in log)
    m["growths"] = sum(d["new"] for d in log)
    m["forgetting"] = max(gs[0][k]["accuracy"] - g[k]["accuracy"] for g in gs for k in "AB")
    for dest, src in (("selected", "selected"), ("all", "attempted")):
        m[dest + "_steps"] = res[src]["attempts"]
        m[dest + "_accepted"] = res[src]["accepted"]
        m[dest + "_length"] = res[src]["length"]
    for k in "CD":
        idx, back = 4 * order.index(k), 4 * order.rindex(k)
        s = [min(g[k]["both_0"], g[k]["both_1"]) for g in gs]
        n80 = next((16 * t for t in range(5) if s[idx + t] >= .8), None)
        assert n80 == res["skill"][k]["learn"]
        m[k + "_n80"] = str(n80) if n80 is not None else "unreached"
        m[k + "_by64"] = n80 is not None
        for step, j in (("first", idx + 1), ("at64", idx + 4), ("return", back), ("final", -1)):
            m[k + "_" + step + "_score"] = s[j]
            m[k + "_" + step] = s[j] >= .8
    start, back = 4 * order.index("D"), 4 * order.rindex("D")
    d = log[start]
    m["D_growth"] = bool(d["new"])
    m["D_panel_pass"] = bool(review.first_growth(d).get("current", False))
    m["D_growth_only_on_return"] = not any(r["new"] for r in log[:back]) and bool(log[back]["new"])
    m["first_breach_in_first_D"] = res["breach"] in range(start + 1, start + 5)
    m["D_op"] = d["operation"]
    return m


def audit_within(raw: dict, arm: str) -> dict:
    """Undo within-window permutations and compare every deployed prediction and update."""
    a, b = (raw["runs"][mode][arm] for mode in ("complete", "within"))
    predictions = operations = 0
    order = raw["order"]
    for i, (x, y) in enumerate(zip(a["decisions"], b["decisions"])):
        phase, w = divmod(i, 4)
        key = order[phase]
        ids = list(range(16))
        if key in "CD" and phase == order.index(key):
            ids = [j % 16 for j in raw["schedules"]["within"][key][w]]
        assert [x["labels"][j] for j in ids] == y["labels"]
        predictions += sum(x["pre"]["reuse"][j] != p for j, p in zip(ids, y["pre"]["reuse"]))
        operations += int(any(x.get(k) != y.get(k) for k in ("operation", "routes", "polarity")))
    shape_changes = 0
    max_delta = 0.
    for x, y in zip(a["vectors"], b["vectors"]):
        if len(x) != len(y):
            shape_changes += 1
        else:
            max_delta = max(max_delta, max(abs(p - q) for p, q in zip(x, y)))
    score_delta = max(abs(x[k][field] - y[k][field])
                      for x, y in zip(a["grades"], b["grades"])
                      for k in "ABCD" for field in x[k])
    return dict(predictions=predictions, operations=operations, shape_changes=shape_changes,
                max_parameter_delta=max_delta, max_score_delta=score_delta,
                passed=not (predictions or operations or shape_changes)
                and max(max_delta, score_delta) <= 1e-10)


def summarize(rows: list[dict]) -> dict:
    """Keep denominators explicit for events, sample costs and first-passage counts."""
    summary = dict(n=len(rows), events={k: sum(r[k] for r in rows) for k in EVENTS},
                   mean={k: mean(r[k] for r in rows) for k in MEASURES},
                   worst_old=min(r["old"] for r in rows), peak=max(r["peak"] for r in rows),
                   parameters=dict(Counter(r["parameters"] for r in rows)),
                   D_operations=dict(Counter(r["D_op"] for r in rows)))
    for k in "CD":
        hist = Counter(r[k + "_n80"] for r in rows)
        summary[k + "_n80"] = {v: hist[v] for v in N80}
    summary["growth_joint"] = {
        f"{g}_{j}": sum(int(r["D_growth"]) == g and int(r["joint"]) == j for r in rows)
        for g in (0, 1) for j in (0, 1)}
    return summary


def intervals(orders: list[str], paths: dict) -> dict:
    """Resample paired seed indices within each order, with equal order weights."""
    rng = np.random.default_rng(33089)
    idx = [np.flatnonzero(np.asarray(orders) == order) for order in ORDERS]
    assert len(idx[0]) == len(idx[1]) and sum(map(len, idx)) == len(orders)
    draws = np.concatenate([rng.choice(i, (10000, len(i))) for i in idx], axis=1)
    comparisons = {f"{arm}_{mode}": (f"{arm}_{mode}", f"{arm}_complete")
                   for arm in trial.ARMS for mode in ("balanced", "within")}
    comparisons["diagnostic"] = ("diagnostic", "combined_balanced")
    result = {}
    for name, (treatment, reference) in comparisons.items():
        deltas = {}
        for key in ("joint", "D_growth", "D_first", "D_by64", "retained", "old",
                    "forgetting", "online", "cost", "parameters"):
            d = np.array([float(a[key]) - float(b[key])
                          for a, b in zip(paths[treatment], paths[reference])])
            low, high = np.quantile(d[draws].mean(axis=1), [.025, .975])
            deltas[key] = dict(delta=float(d.mean()), lo=float(low), hi=float(high))
        result[name] = dict(reference=reference, treatment=treatment, metrics=deltas)
    return result


def main() -> None:
    """Verify seed coverage, physical layout separation and the frozen protocol hash."""
    if not __debug__:
        raise RuntimeError("Assertions are required for auditing.")
    plan = hashlib.sha256(trial.PLAN.read_bytes()).hexdigest()
    paths = {f"{arm}_{mode}": [] for arm in trial.ARMS for mode in trial.MODES}
    paths["diagnostic"] = []
    within = {arm: [] for arm in trial.ARMS}
    orders, changed, roles, layouts = [], [], [], set()
    for seed in trial.SEEDS:
        raw = review.load_run(trial.OUT, seed)
        assert raw["seed"] == seed and raw["plan"] == plan
        order = raw["order"]
        orders.append(order)
        roles.append(tuple(raw["rule"]))
        assert len(set(raw["layouts"])) == 544 and layouts.isdisjoint(raw["layouts"])
        layouts.update(raw["layouts"])
        for arm in trial.ARMS:
            for mode in trial.MODES:
                item = metrics(raw["runs"][mode][arm], order)
                paths[f"{arm}_{mode}"].append(item)
            within[arm].append(audit_within(raw, arm))
        if raw["alternative"] is not None:
            assert not raw["eligibility"]["blocked"]
            changed.append(seed)
        alt = raw["alternative"] or raw["runs"]["balanced"]["combined"]
        paths["diagnostic"].append(metrics(alt, order))
    assert Counter(orders) == {k: 16 for k in ORDERS}
    archived = trial.study.OUT
    prior = [s for s in review.SEEDS if (archived / f"{s}.json.gz").is_file()]
    old_layouts = set()
    old_roles = set()
    for s in prior:
        old = review.load_run(archived, s)
        old_layouts.update(old["layouts"])
        old_roles.add(tuple(old["rule"]))
    overlap = dict(prior_files=len(prior), new_layouts=len(layouts),
                   layout_overlap=len(layouts & old_layouts), unique_roles=len(set(roles)),
                   prior_role_overlap=sum(t in old_roles for t in roles))
    by_order = {order: {name: summarize([r for r, o in zip(rows, orders) if o == order])
                        for name, rows in paths.items()} for order in ORDERS}
    audit = {arm: dict(failures=[s for s, r in zip(trial.SEEDS, rows) if not r["passed"]],
                       predictions=sum(r["predictions"] for r in rows),
                       operations=sum(r["operations"] for r in rows),
                       shape_changes=sum(r["shape_changes"] for r in rows),
                       max_parameter_delta=max(r["max_parameter_delta"] for r in rows),
                       max_score_delta=max(r["max_score_delta"] for r in rows))
             for arm, rows in within.items()}
    output = dict(plan_hash=plan, seeds=trial.SEEDS, orders=orders, overlap=overlap,
                  within=audit, substituted=changed, intervals=intervals(orders, paths),
                  summary={name: summarize(rows) for name, rows in paths.items()},
                  by_order=by_order)
    path = trial.OUT.with_suffix(".json")
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(overlap)
    print(audit)
    for name, cell in output["summary"].items():
        print(name, cell["events"]["joint"], cell["D_n80"])


if __name__ == "__main__":
    main()
