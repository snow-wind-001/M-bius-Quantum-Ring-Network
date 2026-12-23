"""Recount the paired follow-up from the individual receipts. Run at the archive root."""
from __future__ import annotations

import json
from collections import Counter
from math import comb
from statistics import mean

import numpy as np

from experiments.go24_review import (ARMS, EXTRA, FACTORIAL, MODES, OUT, SEEDS, bridge,
                                     first_growth, load_run, study)

EVAL = MODES + EXTRA
RNG = np.random.default_rng(24053)
DRAWS = np.column_stack([2*RNG.integers(0, 16, (10000, 16))+j for j in (0, 1)])


def passed(grade: dict) -> bool:
    return min(grade["both_0"], grade["both_1"]) >= .8


def measure(run: dict, order: str, corr: bool = False) -> dict:
    """Independently recompute qualification, committed predictions and milestones."""
    grades, receipts = run["grades"], run["decisions"]
    assert (len(grades), len(receipts)) == (33, 32)
    old = min(g[k]["accuracy"] for k in "AB" for g in grades)
    keep = all(g[k]["accuracy"] >= max(.8, grades[0][k]["accuracy"]-.05)
               for k in "AB" for g in grades)
    assert all(passed(grades[0][k]) for k in "AB")
    if corr:
        hits = sum(r["hits"] for r in receipts)
    else:
        assert run["result"]["qualified"]
        hits = sum(u == v for r in receipts for u, v in zip(r["pre"]["reuse"], r["labels"]))
        assert sum(r["terms"] for r in receipts) == run["result"]["cost"]
    row = dict(old=old, retained=keep, hits=hits, online=hits/512,
               constant=run["result"]["constant"], labels=run["result"]["labels"])
    if not corr:
        row.update(terms=run["result"]["cost"], params=run["result"]["parameters"])
    for k in "CD":
        i = order.index(k)*4
        assert receipts[i]["key"] == "ABCD".index(k)
        row[k] = dict(early=passed(grades[i+1][k]),
                      acquired=any(passed(grades[i+t][k]) for t in range(5)),
                      returned=passed(grades[4*order.rindex(k)][k]), final=passed(grades[-1][k]),
                      grow=bool(receipts[i].get("new", False)))
        if not corr:
            s = run["result"]["skill"][k]
            assert row[k]["acquired"] == (s["learn"] is not None)
            assert row[k]["early"] == s["first_window"]
            assert row[k]["grow"] == s["first_op"].startswith("grow")
    row["joint"] = keep and all(row[k][t] for k in "CD" for t in ("acquired", "returned", "final"))
    for field in ("old", "retained", "hits", "joint"):
        assert row[field] == run["result"][field]
    return row


def recount(seed: int) -> dict:
    item = load_run(OUT, seed)
    old = load_run(study.OUT, seed)
    prior = load_run(bridge.OUT, seed)
    order = item["order"]
    assert old["order"] == prior["order"] == order
    assert old["rule"] == prior["rule"] == item["rule"]
    result = dict(seed=seed, order=order, overlap=item["overlap"], composition=item["composition"],
                  fork=item["fork"], runs={})
    for mode in EVAL:
        rows = item["runs"][mode]
        resolved = {}
        for arm, path in rows.items():
            if path.get("source") == "go23":
                path = old["runs"][arm]
            elif path.get("source") == "go23_bridge":
                path = prior["runs"][mode][arm]
            resolved[arm] = path
        base = resolved["combined"]
        t = 4*order.index("D")
        first = base["decisions"][t]
        reason = item["fork"][mode]
        assert first_growth(first) == reason
        if mode.startswith("d_"):
            ref = old["runs"]["combined"]
            assert base["vectors"][:t+1] == ref["vectors"][:t+1]
            assert base["decisions"][:t] == ref["decisions"][:t]
        if reason["candidate"] and not reason["blocked"]:
            scores = first["steps"][reason["candidate"]]["scores"][:2]
            ref = first["steps"]["reuse"]["scores"][:2]
            reason["fails"] = dict(
                pairs=not all(map(passed, scores)),
                hits=any(x["hits"] < y["hits"]+1 for x, y in zip(scores, ref)),
                loss=any(x["loss"] > y["loss"]-.01 for x, y in zip(scores, ref)))
            assert any(reason["fails"].values()) == (not reason["current"])
        if "forced" in rows:
            alt = resolved["forced"]
            assert alt["vectors"][:t+1] == base["vectors"][:t+1]
            assert alt["decisions"][:t] == base["decisions"][:t]
            assert all(alt["decisions"][t][f] == first[f] for f in ("pre", "labels", "steps"))
            assert not first["new"] and not reason["blocked"] and alt["decisions"][t]["new"]
        else:
            assert first["new"] or reason["blocked"]
        result["runs"][mode] = {a:measure(r, order, a == "correlation") for a, r in resolved.items()}
    return result


def contrast(gap: list[float]) -> dict:
    """Resample paired streams in their two order strata, reporting percentage points."""
    x = 100*np.asarray(gap, dtype=float)
    assert x.shape == (32,)
    return dict(mean=float(x.mean()), ci=np.quantile(x[DRAWS].mean(1), [.025,.975]).tolist(),
                order=[float(x[i::2].mean()) for i in (0, 1)])


def table(left: list[bool], right: list[bool]) -> dict:
    """Counts ordered as yes/yes, yes/no, no/yes, no/no."""
    return {f"{a}{b}":sum(int(x) == a and int(y) == b for x,y in zip(left,right,strict=True))
            for a in (1,0) for b in (1,0)}


def stats(rows: list[dict]) -> dict:
    out = {f:sum(r[f] for r in rows) for f in ("joint","retained","hits","constant")}
    out.update({f:mean(r[f] for r in rows) for f in ("online","old","labels","terms","params")
                if f in rows[0]})
    for k in "CD":
        out[k] = {t:sum(r[k][t] for r in rows) for t in rows[0][k]}
    return out


def summarize(records: list[dict]) -> dict:
    assert [r["seed"] for r in records] == list(SEEDS)
    assert [r["order"] for r in records] == ["CDACBDBA", "DCBDACAB"]*16
    metrics, effects, forks, composition, overlap = {}, {}, {}, {}, {}
    for mode in EVAL:
        arms = (*ARMS, "correlation") if mode in MODES else ("combined",)
        data = {arm:[r["runs"][mode][arm] for r in records] for arm in arms}
        metrics[mode] = {a:stats(rows) for a, rows in data.items()}
        pairs = data["combined"]
        forced = [r["runs"][mode].get("forced", main) for r, main in zip(records, pairs)]
        changed = [r for r in records if "forced" in r["runs"][mode]]
        blocked = [r["fork"][mode]["blocked"] for r in records if r["fork"][mode]["blocked"]]
        assert len(changed)+len(blocked)+sum(r["D"]["grow"] for r in pairs) == 32
        passed_main = [r["joint"] for r in pairs]
        table_gate = table([r["D"]["grow"] for r in pairs], passed_main)
        t = table([r["runs"]["complete"]["combined"]["joint"] for r in records], passed_main)
        n = t["10"]+t["01"]
        p = min(1., 2*sum(comb(n,j) for j in range(min(t["10"],t["01"])+1))/2**n)
        forks[mode] = dict(growth_joint=table_gate, complete_joint=t, exact_p=p,
                           changed=len(changed), blocked=blocked,
                           failed={k:sum(r["fork"][mode]["fails"][k] for r in changed)
                                   for k in ("pairs","hits","loss")},
                           base_forced=table(passed_main,[r["joint"] for r in forced]),
                           forced_policy=stats(forced))
        effects[mode] = {}
        for k in ("joint","old","online"):
            gaps = dict(
                vs_complete=[float(b[k])-float(r["runs"]["complete"]["combined"][k])
                             for r,b in zip(records,pairs)],
                forcing=[a[k]-b[k] for a,b in zip(forced,pairs)])
            if mode in MODES:
                matrix = np.array([[r[k] for r in data[a]] for a in FACTORIAL], dtype=float)
                a,b,c,d = matrix
                gaps.update(shared_mixed=b-a, shared_separate=d-c,
                            separate_private=c-a, separate_shared=d-b, interaction=d-c-b+a,
                            vs_fixed=a-np.array([r[k] for r in data["fixed"]]))
            effects[mode][k] = {name:contrast(v) for name,v in gaps.items()}
        composition[mode] = {}
        for key in "CD":
            windows = [w for r in records for w in r["composition"][mode][key]]
            composition[mode][key] = {}
            for name, rows in (("first", windows[::4]), ("all", windows)):
                count = [w["positive"] for w in rows]
                cells = [u for w in rows for u in w["cells"]]
                composition[mode][key][name] = dict(label_range=[min(count),max(count)],
                    balanced_labels=count.count(8), cell_range=[min(cells),max(cells)],
                    missing=sum(0 in w["cells"] for w in rows),
                    balanced_cells=sum(w["cells"]==[4]*4 for w in rows))
    for mode in records[0]["overlap"]:
        overlap[mode] = {k:np.sum([r["overlap"][mode][k] for r in records],axis=0).tolist()
                         for k in ("keyed","unkeyed")}
    return dict(summary=metrics, paired_pp=effects, forks=forks, composition=composition,
                overlap_rows=overlap, streams=records)


if __name__ == "__main__":
    result = summarize([recount(s) for s in SEEDS])
    OUT.with_suffix(".json").write_text(json.dumps(result, allow_nan=False, separators=(",",":"))+"\n")
    for name, cond in result["summary"].items():
        print(name, {k:r["joint"] for k,r in cond.items()}, result["forks"][name]["base_forced"])
