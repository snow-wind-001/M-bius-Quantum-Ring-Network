"""Reproduce the supervised routing controls in analysis/go23_plan.md. No games."""
from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.go22_functions import (
    Lesson, Student, make_batch, observe, old_data, passed, prepare, report, transaction, update, verify,
)
from mqr.studies.go22_ring import features, interactions

ROOT = Path("analysis/results")
OUT = ROOT / "go23"
SEEDS = tuple(range(10401, 10432, 2)) + tuple(range(23001, 23064, 2))
MAIN = ("combined", "expand", "sign", "shared", "isolated", "shared_isolated")
ARMS = MAIN + ("fixed", "fixed_extra") + tuple(
    method + suffix for method in ("expand", "combined")
    for suffix in ("_w2", "_w4", "_m16", "_m32"))
KEYS = "ABCD"


def stream(seed: int) -> dict:
    """Fresh physical histories, not a post hoc permutation of exam logits."""
    old = seed < 20000
    rng = random.Random(f"random-hybrid/{seed}")
    tx, ty = (list(range(6)) for _ in range(2))
    if not old:
        rng.shuffle(tx)
        rng.shuffle(ty)
    rule = [tx[1], ty[4], tx[5], ty[0]]
    counter, layouts = 0, []
    generator = torch.Generator().manual_seed(seed)

    def batch(k: int, n: int, held: bool = False) -> Lesson:
        nonlocal counter
        counter += 1
        a, b = rule[:2] if k != 3 else rule[2:]
        left, right = (b, a) if k % 2 else (a, b)
        targets = ((0, left), (1, right))
        moves = make_batch(seed*1000 + counter, n, targets=targets, sealed=held)
        layouts.extend(verify(moves, targets, sealed=held)["layouts"])
        delay = torch.randint(16, (n//4,), generator=generator).repeat_interleave(4)
        v = observe(moves, torch.full((n,), k), 0 if held else delay)
        y = v.signs[:, 0, a]
        if k == 3:
            y = y * v.signs[:, 1, b]
        elif k == 2:
            y = -y
        # Recheck the oracle independently of the ordering used by the model.
        for row, label in zip(moves.tolist(), y.tolist()):
            x0, x1 = [], []
            for p in row[:48:4]:
                (x0 if p % 10 < 5 else x1).append(1 if p >= 50 else -1)
            ans = (x1 if k % 2 else x0)[a]
            assert label == (ans * x0[b] if k == 3 else -ans if k == 2 else ans)
        return Lesson(v, y)

    if old:
        data = prepare(seed, audit=False, hybrid=True)
        counter = 100
    else:
        order = "CDACBDBA" if seed % 4 == 1 else "DCBDACAB"
        prior = [Lesson.join([batch(0, 8), batch(1, 8)]) for _ in range(8)]
        phases = []
        for key in order:
            k = KEYS.index(key)
            phases.append(dict(windows=[batch(k, 16) for _ in range(4)],
                               panels=[batch(i, 16) for i in (k, k, 0, 1)]))
        data = dict(seed=seed, order=order, prior=prior, stream=phases,
                    sealed=[batch(k, 128, True) for k in range(4)])
    for key, phase in zip(data["order"], data["stream"]):
        phase["extra"] = [batch(KEYS.index(key), 16) for _ in range(4)]
    assert len(set(layouts)) == len(layouts)
    data.update(rule=rule, checked_layouts=layouts)
    return data


def dictionary(data: dict) -> dict:
    """Retrieve a signed singleton before considering products, after commitment."""
    rules = {}
    def learn(batch):
        x = interactions(batch.view.signs[:4])
        z = x.T @ batch.labels[:4]
        j = int(z.abs().argmax())
        assert abs(z[j]) == 4
        return j, int(z[j].sign())

    for j in (0, 1):
        rules[j] = learn(data["prior"][0].select(slice(j*8, j*8+4)))
    assert rules[0] == rules[1]
    hits, constant = 0, 0
    for phase in data["stream"]:
        for row in phase["windows"]:
            k = int(row.view.keys[0])
            j, p = rules.get(k, rules[0])
            guess = p * interactions(row.view.signs)[:, j]
            score = int((guess == row.labels).sum())
            hits += score
            constant += score if k in rules else int((row.labels > 0).sum())
            if k not in rules:
                rules[k] = learn(row)
    for k, row in enumerate(data["sealed"]):
        j, p = rules[k]
        assert (p * interactions(row.view.signs)[:, j] == row.labels).all()
    assert (hits, constant) == (488, 496)
    return dict(hits=hits, constant=constant, rules=rules)


def inspect_steps(receipts: list[dict], selected: bool) -> dict:
    """All attempts include shadow costs. A veto before fitting is counted separately."""
    out = Counter()
    for r in receipts:
        for name, item in r["steps"].items():
            if selected and name != r["operation"]:
                continue
            if "step" not in item:
                out["infeasible"] += 1
                continue
            s = item["step"]
            out.update(attempts=1, accepted=int(s["accepted"]), projected=s["projected"],
                       halved=int(s["backtracks"] > 0), halvings=s["backtracks"],
                       rejected=int(not s["accepted"]), length=s["step"])
            for key, ok in item.get("checks", {}).items():
                out[f"fail_{key}"] += int(not ok)
    return dict(out)


def fit(name: str, data: dict) -> dict:
    """One paired supervised run with an optional resource or timing intervention."""
    fixed = name.startswith("fixed")
    width = 8 if name == "fixed_extra" else 4
    panels = 0 if fixed else int(name[-2:]) if "_m" in name else 64
    at = int(name[-1]) if "_w" in name else 1
    model = Student("mixed" if fixed else "guard" if name == "sign"
                    else "dynamic" if "isolated" in name else "linked")
    if not fixed and not name.startswith("expand"):
        model.polarity = [1]*4
    model.shared_memory = name.startswith("shared")
    for row in data["prior"]:
        update(model, row.view, row.labels, None)
    guard, replay = old_data(model, data["prior"])
    guard = replace(guard, weight_by_link=True)
    prior = Lesson.join(data["prior"])
    exams = Lesson.join(data["sealed"][:2])
    grades, log, refit, states, archive = [], [], [], [], {}
    def check():
        grades.append(report(model, data["sealed"]))
        states.append(model.vector().tolist())
        # Readout fit on prior labels is strictly offline. No exam labels until scoring.
        def code(batch):
            return features(batch.view, model.theta[0], model.arm)[0].flatten(1)
        x = code(prior)
        beta = torch.linalg.solve(x.T @ x + 1e-9*torch.eye(12, dtype=x.dtype), x.T @ prior.labels)
        correct = ((code(exams) @ beta > 0) == (exams.labels > 0))
        refit.append(correct.double().view(2, -1).mean(1).tolist())

    check()
    for phase in data["stream"]:
        rows = phase["windows"] + (phase["extra"] if width == 8 else [])
        for t, row in enumerate(rows, 1):
            start = len(log) % 8 * 4
            monitor = None
            if panels and t == at:
                index = torch.arange(panels//4).repeat(64//panels)
                monitor = [p.select(index) for p in phase["panels"]]
            model, r = transaction(model, row, guard, replay.select(slice(start, start+4)),
                                   monitor, archive)
            assert float(guard.slack(model).min()) >= -1e-8
            log.append(r)
            check()
        key = r["key"]
        if key >= 2 and not fixed and name != "sign":
            archive[key] = row.select(torch.arange(8))
    if data["seed"] < 20000 and name in MAIN[:5]:
        path = ROOT / f"go22_polarity/hybrid-{name}-{data['seed']}.json"
        reference = json.loads(path.read_text())["train"]
        assert log == reference["receipts"] and grades == reference["stages"]

    order = data["order"]
    first = {k: order.index(k)*width for k in "CD"}
    count = [sum(a == b for a,b in zip(r["pre"]["reuse"], r["labels"])) for r in log]
    hits = sum(c for i,c in enumerate(count) if i % width < 4)
    cold = [count[i] for i in first.values()]
    constant = hits - sum(cold) + sum(sum(log[i]["labels"]) for i in first.values())
    abb = [min(g[k]["accuracy"] for k in "AB") for g in grades]
    breach = next((i for i, g in enumerate(grades) if any(
        g[k]["accuracy"] < max(.8, grades[0][k]["accuracy"]-.05) for k in "AB")), None)
    qualified = len(guard.floor) == 16 and all(passed(grades[0][k]) for k in "AB")
    skill = {}
    for k, i in first.items():
        j = order.rindex(k)*width
        skill[k] = dict(first_window=passed(grades[i+1][k]),
                        learn=next((t*16 for t in range(5) if passed(grades[i+t][k])), None),
                        returned=passed(grades[j][k]), final=passed(grades[-1][k]),
                        first_op=log[i+at-1]["operation"])
    joint = qualified and breach is None and all(
        x["learn"] is not None and x["returned"] and x["final"] for x in skill.values())
    result = dict(joint=joint, qualified=qualified, breach=breach, old=min(abb),
                  refit=min(min(z) for z in refit), hits=hits, constant=constant, cold=cold,
                  extra=sum(count)-hits, skill=skill, accuracy_path=abb, refit_path=refit,
                  retained=breach is None, labels=128+128*width+8*panels,
                  cost=sum(r["terms"] for r in log), parameters=len(states[-1]),
                  selected=inspect_steps(log, True), attempted=inspect_steps(log, False))
    return dict(result=result, grades=grades, decisions=log, vectors=states)


def run(seed: int) -> dict:
    torch.set_num_threads(1)
    data = stream(seed)
    info = dict(seed=seed, order=data["order"], rule=data["rule"], dictionary=dictionary(data))
    rows = {a: fit(a, data) for a in ARMS}
    payload = dict(**info, layouts=data["checked_layouts"], runs=rows)
    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    (OUT / f"{seed}.json.gz").write_bytes(gzip.compress(blob, compresslevel=5, mtime=0))
    return dict(**info, arms={k:v["result"] for k,v in rows.items()})


def summary(records: list[dict]) -> dict:
    """Use paired resampling within teaching order, preserving equal stratum weights."""
    res = {}
    delta = {}
    rng = np.random.default_rng(7223)
    n = len(records)
    assert len({r["order"] for r in records[::2]}) == len({r["order"] for r in records[1::2]}) == 1
    picks = np.column_stack([2*rng.integers(0, n//2, (10000, n//2))+j for j in (0,1)])
    for arm in ARMS:
        rows = [r["arms"][arm] for r in records]
        totals = {k:sum(r[k] for r in rows) for k in ("joint","retained","qualified")}
        for k in ("hits","constant","old","refit","extra","cost","labels","parameters"):
            totals[k] = mean(r[k] for r in rows)
        for k in ("C","D"):
            a = [r["skill"][k] for r in rows]
            totals[k] = {m:sum(x[m] for x in a) for m in ("first_window","returned","final")}
            totals[k]["learn"] = dict(Counter(str(x["learn"]) for x in a))
            totals[k]["first_op"] = dict(Counter(x["first_op"] for x in a))
        for k in ("selected","attempted"):
            counts = Counter()
            for r in rows:
                counts.update(r[k])
            totals[k] = dict(counts)
        res[arm] = totals
        delta[arm] = {}
        for k, factor in (("hits", 100/512),("constant", 100/512),("old",100),("joint",100)):
            gap = np.array([float(r["arms"]["combined"][k])-row[k]
                            for r,row in zip(records,rows)])*factor
            delta[arm][k] = dict(average=gap.mean(), by_order=[gap[j::2].mean() for j in (0,1)],
                                 ci=np.quantile(gap[picks].mean(1), [.025,.975]).tolist())
    return dict(arms=res, combined_minus=delta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, SEEDS))
    result = dict(historical=summary(results[:16]), fresh=summary(results[16:]), streams=results)
    (OUT.parent / "go23.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)+"\n")
    print(len(results), "streams,", len(ARMS), "policies, archived branches replayed exactly")
