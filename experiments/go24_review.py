"""Targeted cohort-IV interventions. Run from the repository root, one process per stream."""
from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
import torch

from experiments import go23_bridge as bridge
from experiments import go23_expansion as study
from mqr.studies import go22_control as control
from mqr.studies.go22_control import Lesson, passed, scores
from mqr.studies.go22_ring import interactions

OUT = Path("analysis/results/go24")
MODES = ("complete", "split", "balanced", "independent")
EXTRA = ("d_split", "d_balanced", "d_independent", "c_split")
FACTORIAL = ("combined", "shared", "isolated", "shared_isolated")
ARMS = FACTORIAL + ("fixed", "expand")
SEEDS = bridge.SEEDS


def balanced(rows: list[Lesson], seed: int, key: int) -> tuple[list[Lesson], dict]:
    """Return a Latin schedule on 16 quartets. Entries are original indices in [0,64)."""
    rng = random.Random(f"balanced-review/{seed}/{key}")
    groups = rng.sample(range(16), 16)
    index = [rng.sample([4*q + (g+w) % 4 for g, q in enumerate(groups)], 16)
             for w in range(4)]
    assert sorted(sum(index, [])) == list(range(64))
    assert all(len(set(i//4 for i in win)) == 16 for win in index)
    lesson = Lesson.join(rows)
    return [lesson.select(win) for win in index], dict(row_indices=index, groups=groups)


def conditions(source: dict) -> tuple[dict, dict]:
    """Reuse the same per-key permutations in joint and single-key interventions."""
    data, schedule = {}, {}
    for mode in MODES:
        if mode != "balanced":
            data[mode], schedule[mode] = bridge.variant(source, mode)
            continue
        phases = source["stream"].copy()
        schedule[mode] = {}
        for k, name in enumerate("CD", 2):
            i = source["order"].index(name)
            w, info = balanced(phases[i]["windows"], source["seed"], k)
            phases[i] = dict(phases[i], windows=w)
            schedule[mode][name] = dict(phase=i, **info)
        data[mode] = dict(source, stream=phases)
    for mode in EXTRA:
        key, name = mode.split("_")
        i = source["order"].index(key.upper())
        phases = source["stream"].copy()
        phases[i] = data[name]["stream"][i]
        data[mode] = dict(source, stream=phases)
    return data, schedule


def composition(data: dict) -> dict:
    """Measure actual canonical cells and signed labels, independent of row ordering."""
    out = {}
    for key in "CD":
        idx = data["order"].index(key)
        a, b = data["rule"][:2] if key == "C" else data["rule"][2:]
        out[key] = []
        for row in data["stream"][idx]["windows"]:
            x, y = row.view.signs[:, 0, a], row.view.signs[:, 1, b]
            assert torch.equal(row.labels, -x if key == "C" else x*y)
            cells = 2*(x > 0).long() + (y > 0).long()
            out[key].append(dict(cells=torch.bincount(cells, minlength=4).tolist(),
                                 positive=int((row.labels > 0).sum())))
    return out


def matches(data: dict, monitors: int = 64, extra: bool = False) -> dict:
    """Count exam rows (not unique patterns) seen with or without a key."""
    def ids(row):
        view = row.view
        bits = (view.signs.flatten(1) > 0).long()
        return (4096*view.keys + bits @ (2**torch.arange(11, -1, -1))).tolist()
    lessons = list(data["prior"])
    panels = []
    for phase in data["stream"]:
        lessons.extend(phase["windows"])
        if extra:
            lessons.extend(phase["extra"])
        for p in phase["panels"]:
            panels.extend(ids(p)[:monitors//4])
    teaching = ids(Lesson.join(lessons))
    exam = ids(Lesson.join(data["sealed"]))
    def count(exposed, mod):
        seen = {v % mod for v in exposed}
        return sum((k % mod) in seen for k in exam)
    return {name: [count(teaching, mod), count(teaching + panels, mod)]
            for name, mod in (("keyed", 16384), ("unkeyed", 4096))}


def correlation(data: dict) -> dict:
    """Signed cumulative correlation on raw coordinates, no access to group boundaries."""
    weights = torch.zeros((4, 48), dtype=torch.float64)
    known = {0, 1}
    def logits(row):
        x = interactions(row.view.signs)
        selected = torch.where(row.view.keys < 2, 0, row.view.keys)
        j = weights.abs().argmax(1)
        v = weights[torch.arange(4), j].sign()
        return x[torch.arange(len(x)), j[selected]] * v[selected]
    def check():
        return {k: scores(logits(row), row.labels)
                for k, row in zip("ABCD", data["sealed"])}
    for row in data["prior"]:
        weights[0] += interactions(row.view.signs).T @ row.labels
    grades, calls = [check()], []
    hits = constant = 0
    for phase in data["stream"]:
        for row in phase["windows"]:
            key = int(row.view.keys[0])
            j = 0 if key < 2 else key
            if key not in known:
                weights[key] = weights[0]
            committed = logits(row) > 0
            correct = int((committed == (row.labels > 0)).sum())
            hits += correct
            constant += correct if key in known else int((row.labels > 0).sum())
            if key not in known:
                weights[key].zero_()
            known.add(key)
            weights[j] += interactions(row.view.signs).T @ row.labels
            calls.append(dict(pre=committed.int().tolist(), hits=correct, key=key,
                              accumulated=weights[j].int().tolist()))
            grades.append(check())
    keep = all(min(g[k]["accuracy"]-max(.8, grades[0][k]["accuracy"]-.05)
                   for k in "AB") >= 0 for g in grades)
    skills = {}
    for k in "CD":
        first = data["order"].index(k)*4
        skills[k] = dict(acquired=any(passed(grades[first+t][k]) for t in range(5)),
                         early=passed(grades[first+1][k]), final=passed(grades[-1][k]),
                         returned=passed(grades[data["order"].rindex(k)*4][k]))
    success = keep and all(passed(grades[0][k]) for k in "AB") and all(
        s["acquired"] and s["returned"] and s["final"] for s in skills.values())
    return dict(grades=grades, decisions=calls, result=dict(
        joint=success, retained=keep, hits=hits, online=hits/512, constant=constant,
        old=min(g[k]["accuracy"] for g in grades for k in "AB"), labels=640, **skills))


def first_growth(receipt: dict) -> dict:
    """Check numerical, anchor, old-panel and recall admissibility before intervention."""
    candidates = [n for n in receipt["steps"] if n.startswith("grow")]
    if not candidates:
        return dict(candidate=None, blocked=["absent"])
    name, = candidates
    proposal = receipt["steps"][name]
    if not proposal["feasible"]:
        return dict(candidate=name, blocked=["floors"])
    blocked = [k for k in ("old", "recall") if not proposal["checks"][k]]
    if not proposal["step"]["accepted"]:
        blocked.append("numerical")
    return dict(candidate=name, blocked=blocked, current=proposal["checks"]["new"])


def intervene(data: dict, normal: dict) -> tuple[dict | None, dict]:
    """D only. Replay the prefix and change only the first D selection if eligible."""
    phase = data["order"].index("D")
    index = phase * 4
    base = normal["decisions"][index]
    decision = first_growth(base)
    if decision["blocked"] or base["new"]:
        return None, decision
    choose = control.admit
    count = 0
    def force(reports):
        nonlocal count
        selected = choose(reports)
        count += 1
        if count == phase + 1:
            assert selected == base["operation"] and reports == base["steps"]
            return decision["candidate"]
        return selected
    with patch.object(control, "admit", force):
        alt = study.fit("combined", data)
    assert count == 8
    assert normal["vectors"][:index+1] == alt["vectors"][:index+1]
    assert normal["decisions"][:index] == alt["decisions"][:index]
    for field in ("pre", "labels", "steps", "terms"):
        assert base[field] == alt["decisions"][index][field]
    assert alt["decisions"][index]["new"] == 1
    return alt, decision


def load_run(folder: Path, seed: int) -> dict:
    with gzip.open(folder / f"{seed}.json.gz", "rt") as f:
        return json.load(f)


def run(seed: int) -> int:
    """Fit only missing paths, retaining exact references to the earlier transactions."""
    torch.set_num_threads(1)
    source = study.stream(seed)
    old = load_run(study.OUT, seed)
    prior = load_run(bridge.OUT, seed)
    data, schedules = conditions(source)
    assert old["layouts"] == source["checked_layouts"]
    for mode in ("split", "independent"):
        assert json.loads(json.dumps(schedules[mode])) == prior["inputs"][mode]
    payload = dict(seed=seed, order=source["order"], rule=source["rule"],
                   schedules=schedules, runs={}, fork={}, overlap={}, composition={})
    for mode, task in data.items():
        steps = {}
        payload["runs"][mode] = steps
        grouped = composition(task)
        payload["composition"][mode] = grouped
        if mode in ("balanced", "complete"):
            assert all(c == dict(cells=[4]*4, positive=8) for v in grouped.values() for c in v)
        payload["overlap"][mode] = matches(task)
        if mode in MODES:
            steps["correlation"] = correlation(task)
        for arm in (ARMS if mode in MODES else ("combined",)):
            if mode == "complete":
                row = old["runs"][arm]
                steps[arm] = dict(source="go23")
            elif mode in ("split", "independent") and arm in bridge.ARMS:
                row = prior["runs"][mode][arm]
                steps[arm] = dict(source="go23_bridge")
            else:
                row = steps[arm] = study.fit(arm, task)
            if arm == "combined":
                branch, reason = intervene(task, row)
                payload["fork"][mode] = reason
                if branch:
                    steps["forced"] = branch
    for name, m, more in (("m16", 16, False), ("m32", 32, False),
                          ("fixed", 0, False), ("fixed_extra", 0, True)):
        payload["overlap"][name] = matches(source, m, more)
    OUT.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    (OUT / f"{seed}.json.gz").write_bytes(gzip.compress(blob, compresslevel=4, mtime=0))
    return seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done in pool.map(run, [args.seed] if args.seed else SEEDS):
            print(done, flush=True)
