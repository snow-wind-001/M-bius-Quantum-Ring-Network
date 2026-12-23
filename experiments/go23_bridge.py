"""Post-hoc teaching control on cohort IV legal histories. Run from the project root.

Only the first 64 teaching rows of each new key change. Admission and evaluation
continue to use the original complete quartets. This reuses the inspected cohort.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.go23_expansion import Lesson, fit, make_batch, observe, stream, verify

OUT = Path("analysis/results/go23_bridge")
SEEDS = tuple(range(23001, 23064, 2))
ARMS = ("combined", "shared_isolated", "fixed", "expand")
MODES = ("complete", "split", "independent")


def split_windows(rows: list[Lesson], seed: int, key: int) -> tuple[list[Lesson], dict]:
    """Shuffle the four members of each group, then permute 16 groups per window."""
    rng = random.Random(f"split-bridge/{seed}/{key}")
    original = Lesson.join(rows)
    index = [rng.sample(range(4*g, 4*g+4), 4) for g in range(16)]
    schedule = [rng.sample(list(ids), 16) for ids in zip(*index)]
    assert sorted(sum(schedule, [])) == list(range(64))
    assert all(len({x//4 for x in win}) == 16 for win in schedule)
    return [original.select(win) for win in schedule], dict(row_indices=schedule)


def independent(data: dict, key: int) -> tuple[list[Lesson], dict]:
    """Generate 64 fresh quartet layouts, paying for exactly one random member each."""
    seed = data["seed"]
    code = seed*1000 + 500 + key
    rng = random.Random(f"independent-bridge/{seed}/{key}")
    a, b = data["rule"][:2] if key == 2 else data["rule"][2:]
    left, right = (a, b) if key == 2 else (b, a)
    targets = ((0, left), (1, right))
    moves = make_batch(code, 256, targets=targets, sealed=False)
    layouts = verify(moves, targets, sealed=False)["layouts"]
    assert len(set(layouts)) == 64
    schedule = [4*i+rng.randrange(4) for i in range(64)]
    delay = [rng.randrange(16) for _ in schedule]
    chosen = moves[schedule]
    view = observe(chosen, torch.full((64,), key), torch.tensor(delay))
    labels = []
    for row in chosen.tolist():
        x, y = [], []
        for point in row[:48:4]:
            (x if point % 10 < 5 else y).append(1 if point >= 50 else -1)
        labels.append(-x[left] if key == 2 else x[left]*y[right])
    lesson = Lesson(view, torch.tensor(labels, dtype=torch.float64))
    expected = -view.signs[:, 0, a] if key == 2 else view.signs[:, 0, a]*view.signs[:, 1, b]
    assert torch.equal(expected, lesson.labels)
    return ([lesson.select(slice(i, i+16)) for i in range(0, 64, 16)],
            dict(generator_seed=code, targets=targets, layouts=layouts, delays=delay,
                 row_indices=schedule, selected_moves=chosen.tolist()))


def variant(source: dict, mode: str) -> tuple[dict, dict]:
    """Use the exact same objects for every other training window, panel and exam."""
    phases = source["stream"].copy()
    detail = {}
    layouts = set(source["checked_layouts"])
    for key in (2, 3):
        name = "ABCD"[key]
        i = source["order"].index(name)
        origin = phases[i]
        if mode == "split":
            windows, info = split_windows(origin["windows"], source["seed"], key)
        elif mode == "independent":
            windows, info = independent(source, key)
            assert not layouts.intersection(info["layouts"])
            layouts.update(info["layouts"])
        else:
            assert mode == "complete"
            windows, info = origin["windows"], {}
        assert len(windows) == 4 and all(len(w.view) == 16 for w in windows)
        assert all((w.view.keys == key).all() for w in windows)
        phases[i] = dict(origin, windows=windows)
        detail[name] = dict(phase=i, **info)
    data = dict(source, stream=phases)
    for i, (s, t) in enumerate(zip(source["stream"], phases)):
        assert t["panels"] is s["panels"] and t["extra"] is s["extra"]
        if i not in [detail[k]["phase"] for k in "CD"]:
            assert s is t
    return data, detail


def record(row: dict) -> dict:
    """Audit committed hits and retain distinct continuous and end-only endpoints."""
    r = row["result"]
    grades, decisions = row["grades"], row["decisions"]
    assert len(grades) == 33 and len(decisions) == 32
    assert sum(sum(u == v for u, v in zip(d["pre"]["reuse"], d["labels"]))
               for d in decisions) == r["hits"]
    old_final = min(grades[-1][k]["accuracy"] for k in "AB")
    held_final = all(grades[-1][k]["accuracy"] >= max(.8, grades[0][k]["accuracy"]-.05)
                     for k in "AB")
    return dict(**r, online=r["hits"]/512, old_final=old_final, retained_final=held_final)


def run(seed: int) -> dict:
    """Repeat the complete condition and compare to every field of the original log."""
    torch.set_num_threads(1)
    original = stream(seed)
    reference = json.loads(gzip.decompress((OUT.parent / "go23" / f"{seed}.json.gz").read_bytes()))
    assert original["checked_layouts"] == reference["layouts"]
    assert original["rule"] == reference["rule"] and original["order"] == reference["order"]
    info = dict(seed=seed, order=original["order"], rule=original["rule"])
    detail, steps, results = {}, {}, {}
    for mode in MODES:
        data, detail[mode] = variant(original, mode)
        runs = {arm: fit(arm, data) for arm in ARMS}
        results[mode] = {a: record(r) for a, r in runs.items()}
        if mode == "complete":
            assert runs == {arm: reference["runs"][arm] for arm in ARMS}
            # Avoid duplicating cohort IV logs. The exact references are retained by seed.
            steps[mode] = dict(source=f"go23/{seed}.json.gz", arms=ARMS)
        else:
            steps[mode] = runs
    blob = json.dumps(dict(**info, inputs=detail, runs=steps), separators=(",", ":"),
                      allow_nan=False).encode()
    (OUT / f"{seed}.json.gz").write_bytes(gzip.compress(blob, compresslevel=5, mtime=0))
    return dict(**info, results=results, new_layouts=sum(
        (detail["independent"][key]["layouts"] for key in "CD"), []))


def summarize(rows: list[dict]) -> dict:
    """Report all seeds and descriptive paired bootstrap contrasts by order."""
    ids = sum((r.pop("new_layouts") for r in rows), [])
    assert len(set(ids)) == len(ids) == 32*128
    old = set()
    for seed in SEEDS:
        item = json.loads(gzip.decompress((OUT.parent / "go23" / f"{seed}.json.gz").read_bytes()))
        old.update(item["layouts"])
    assert set(ids).isdisjoint(old)
    assert Counter(r["order"] for r in rows) == {"CDACBDBA": 16, "DCBDACAB": 16}
    rng = np.random.default_rng(7341)
    draws = np.column_stack([rng.integers(0, 16, (10000, 16))*2+i for i in (0, 1)])
    stats, effects = {}, {}
    for mode in MODES:
        stats[mode], effects[mode] = {}, {}
        for a in ARMS:
            group = [r["results"][mode][a] for r in rows]
            entry = {k:sum(b[k] for b in group)
                     for k in ("qualified", "joint", "retained", "retained_final")}
            for k in ("hits", "online", "old", "old_final", "labels", "parameters", "cost"):
                entry[k] = mean(b[k] for b in group)
            for k in "CD":
                skill = [r["skill"][k] for r in group]
                entry[k] = {name:sum(x[name] for x in skill)
                            for name in ("first_window", "returned", "final")}
                entry[k]["first_op"] = dict(Counter(x["first_op"] for x in skill))
                entry[k]["learn"] = dict(Counter(str(x["learn"]) for x in skill))
            stats[mode][a] = entry
            if mode != "complete":
                effects[mode][a] = {}
                for k in ("joint", "online", "old"):
                    gap = 100*np.asarray([r["results"][mode][a][k] -
                                          r["results"]["complete"][a][k] for r in rows])
                    effects[mode][a][k] = dict(mean=gap.mean(),
                        by_order=[gap[i::2].mean() for i in (0, 1)],
                        ci=np.quantile(gap[draws].mean(1), [.025, .975]).tolist())
    return dict(scope="Post-hoc paired intervention on cohort IV first C and D phases only",
                independent_new_layouts=len(ids), summary=stats,
                modified_minus_complete_pp=effects, streams=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=parser.parse_args().workers) as pool:
        result = summarize(list(pool.map(run, SEEDS)))
    OUT.with_suffix(".json").write_text(json.dumps(result, separators=(",", ":"),
                                                  allow_nan=False) + "\n")
    for mode, arms in result["summary"].items():
        for a, r in arms.items():
            print(mode, a, r["C"]["first_window"], r["D"]["first_window"],
                  r["joint"], r["retained"], r["online"], flush=True)
