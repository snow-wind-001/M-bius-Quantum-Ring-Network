"""E28 controlled correction study. The teacher and held-out combinations live here."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from experiments.buoyant_followup import rotated, inputs
from experiments.buoyant_study import OUT, ROOT, FIELDS, PROGRAMS, menu, prefix, verdict, paper
from mqr.studies.dune_revision import ARMS, Revision

SEEDS = range(28151, 28183)
TRIAL = OUT/"dune_revision.json"


def signature() -> dict:
    d = inputs()
    for name in ("analysis/dune_revision_plan.md", "experiments/dune_revision.py",
                 "mqr/studies/dune_revision.py", "mqr/studies/buoyant_guard.py"):
        d[name] = sha256((ROOT/name).read_bytes()).hexdigest()
    return d


def curriculum(seed: int) -> tuple:
    """One phrase per value. Every metric sees all four lags in both splits."""
    rng = random.Random(seed)
    keys = rotated()
    words = [[rng.choice(group) for group in field] for field in FIELDS]
    queries = [tuple(keys[words[r][v]] for r, v in enumerate(p)) for p in PROGRAMS]
    teach = []
    for m in range(6):
        d = rng.sample(range(4), 4)
        teach.extend(m*8+4*(i//2)+x for i, x in enumerate(d))
    hold = sorted(set(range(48))-set(teach))
    a, b, c, other = rng.sample(range(6), 4)
    h = rng.choice([0, 3])
    poison = rng.choice([p for p in teach if p//8 == other])
    stages = []
    for t in range(9):
        goal = list(range(48))
        for i, (m, _, depth) in enumerate(PROGRAMS):
            if t == 6 and depth == h:
                goal[i] += 3-2*h
            if t in (3, 4) and m == a:
                goal[i] += 8*((b if t == 3 else c)-a)
        plans = []
        if t == 8:
            plans.extend([(poison, poison, poison+8*(a-other))]*4)
        for i in rng.sample(teach, 24):
            teacher = i+8*(b-a) if t <= 1 and i//8 == a else goal[i]
            plans.append((i, goal[i], teacher))
        selected = [i for i in hold if (i % 4 == h if t in (6, 7) else i//8 == (other if t == 8 else a))]
        stages.append((plans, selected, goal))
    stable = [i for i in hold if i//8 != a and i % 4 != h]
    return queries, stages, stable, hold, dict(a=a, b=b, c=c, h=h, other=other, poison=poison)


def evaluate(args: tuple) -> tuple:
    seed, arm, success = args
    student = Revision(arm)
    queries, stages, stable, hold, meta = curriculum(seed)
    stages_out, edits = [], []
    elapsed = 0.
    digest = sha256()
    now = perf_counter()
    peak = 0
    for t, (plan, selected, goal) in enumerate(stages):
        paid = student.count["paid"]
        paths, refresh, fees = [], [], []
        correct = changed = altered = 0
        initial_count = student.count.copy()
        start_locks = len(student.labels)
        start_t = perf_counter()

        def panel() -> None:
            nonlocal elapsed
            before = perf_counter()
            results = {i: student.infer(queries[i])[0] for i in hold}
            new = sum(int(success[goal[i], results[i]]) for i in selected)
            kept = sum(int(success[i, results[i]]) for i in stable)
            point = [student.count["paid"]-paid, new, kept]
            if not paths or paths[-1][1:] != point[1:]:
                paths.append(point)
            elapsed += perf_counter()-before

        panel()
        for i, true, billed in plan:
            student.begin(queries[i])
            monitored = student.tracking
            before = student.count["paid"]
            touched = i in {j for j in range(48) if (
                j % 4 == meta["h"] if t in (6, 7) else j//8 == (meta["other"] if t == 8 else meta["a"]))}
            altered += int(touched)*32
            for _ in range(2):
                rng = random.Random(280000000+seed*500+student.count["games"])
                board = prefix(rng)
                student.open()
                for m in board.move_history:
                    student.push(m)
                trace = [board.move_history[:]]
                for step in range(16):
                    pair = tuple(menu(board, rng, 2))
                    a, buy = student.offer(board.board.copy(), pair)
                    old = board.copy()
                    board.play(pair[a])
                    student.push(pair[a])
                    reply = menu(board, rng, 1)[0]
                    board.play(reply)
                    student.push(reply)
                    y, _ = verdict(old, pair, true)
                    z = verdict(old, pair, billed)[0] if true != billed else y
                    student.settle(bool(a == z) if buy else None)
                    correct += int(a == y)
                    changed += int(a == y and touched)
                    trace.append((pair, a, reply, buy, z, y))
                    if student.last_edit:
                        edits.append([t, i, true, billed, *student.last_edit])
                        panel()
                board.play(100)
                board.play(100)
                assert board.game_over
                digest.update(json.dumps(trace, separators=(",", ":")).encode())
                if monitored:
                    assert student.purchases == 4
            student.finish()
            peak = max(peak, student.payload())
            if not monitored:
                panel()
            # Interference is scored on unchanged, never-taught combinations.
            fees.append(student.count["paid"]-before)
            if t == 8 and len(fees) == 4:
                refresh = [paths[-1][1], paths[-1][2]]
        panel()
        total = student.count["paid"]-paid
        assert total == sum(fees)
        stages_out.append(dict(t=t, brief=refresh, ledger=fees, count=dict(student.count-initial_count),
                               paths=paths, targets=len(selected), stable=len(stable), hit=correct,
                               affected=altered, affected_hit=changed, locks=start_locks,
                               payload=student.payload(), trace_s=perf_counter()-start_t))
    raw_s = perf_counter()-now
    assert student.count["paid"] == sum(student.count[k] for k in ("initial", "watch", "validate"))
    return (seed, arm, dict(meta=meta, phases=stages_out, edits=edits, count=dict(student.count),
                            elapsed=raw_s-elapsed, panel_time=elapsed, payload_peak_end=peak,
                            peak_aux=student.peak_aux, update_arrays=student.peak_update,
                            drift=max(m.drift for m in student.mem), path=sum(m.path for m in student.mem),
                            digest=digest.hexdigest()))


def main() -> None:
    stamp = signature()
    scores, ties = paper(seed=2816001)
    success = scores.min(2) >= .8
    rows = {s: {} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for seed, arm, obj in pool.map(evaluate, [(s, a, success) for s in SEEDS for a in ARMS]):
            rows[seed][arm] = obj
            if arm == ARMS[-1]:
                print(seed, flush=True)
    assert stamp == signature()
    TRIAL.write_text(json.dumps(dict(signature=stamp, scores=scores.tolist(), ties=ties.tolist(),
                         rows=rows), separators=(",", ":"), allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
