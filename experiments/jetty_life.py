"""E15 chronological MovieLens replay. Aggregate output only, no user or movie records."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.buoy_natural import (
    ARCHIVE, BASE, ROOT, SOURCE, Phase, bootstrap, embedding, interval, marks, partitions,
    popularity, source, spacing, split,
)
from mqr.studies.buoy_natural import State, adapt
from mqr.studies.harbor_natural import checked
from mqr.studies.jetty_life import (
    ACTIONS, PERIODS, Bank, Samples, decide, forecast, payload, protect, teach,
)

PLAN = ROOT/"analysis/jetty_life_plan.md"
LOCK = "b9cfec8ed8ad75c97e2b2c808e0e87c63a179183a868ac169ad69ebaeee86b0c"
OUT = ROOT/"analysis/results/jetty_life.json"
ARMS = ("dynamic", "fixed", "zero_pair", "free", "single", "safe4", "safe6", "carry6", "frozen")
DIAGNOSTICS = ("teach_sleep", "fixed_winner")
MULTI = ("dynamic", "fixed", "zero_pair", "free", *DIAGNOSTICS)


def continuation(u: np.ndarray, count: int = 6) -> tuple[list, list]:
    """Reuse twelve E14 stages. Split later supports into 4 teaching and 2 later monitoring."""
    old = split(u, 12)
    if len(old) < 12:
        return old, []
    time = u[:, 3]
    last = old[-1][-1, 3]
    stages = []
    for _ in range(count):
        rows = []
        for size in (4, 2, 4):
            i = np.searchsorted(time, last, side="right")
            if i+size > len(u):
                return old, stages
            rows.append(u[i:i+size])
            last = rows[-1][-1, 3]
        stages.append(np.concatenate(rows))
    return old, stages


def examples(records: np.ndarray, x: np.ndarray, prior: np.ndarray) -> tuple[Samples, np.ndarray]:
    items = records[:, :, 1]
    return Samples(x[items], records[:, :, 3], prior[items]), (records[:, :, 2] >= 4).astype(float)


@dataclass
class Trial:
    root: State
    anchors: Samples
    original: np.ndarray
    old: Samples
    old_y: np.ndarray
    stages: list


def build(users: list, x: np.ndarray, prior: np.ndarray) -> tuple[Trial, list]:
    selected, support = [], np.zeros(6, dtype=np.int64)
    for u in users:
        old, stages = continuation(u)
        support[:len(stages)] += 1
        if len(stages) == 6:
            selected.append((old, stages))
    warm = np.array([s[0] for s in selected])
    new = np.array([s[1] for s in selected])
    state, anchors = None, []
    for i in range(12):
        a, b = warm[:, i, :8], warm[:, i, 8:]
        p = Phase(a[:, :, 1], a[:, :, 3], (a[:, :, 2] >= 4).astype(float),
                  b[:, :, 1], b[:, :, 3], (b[:, :, 2] >= 4).astype(float))
        mask = spacing(8 if i < 6 else 6)
        ledger = marks(p, x, prior, np.broadcast_to(mask, p.y.shape))
        anchors.append(a[:, mask][:, 0])
        state, _ = adapt(ledger, BASE, state)
    saved, _ = examples(np.stack(anchors, axis=1), x, prior)
    original = forecast(state, 1., saved, True)
    old, old_y = examples(warm[:, :, 8:].reshape(len(selected), -1, 4), x, prior)
    stages = []
    last = old.clock[:, -1]
    for i in range(6):
        a = new[:, i]
        checked(np.all((last < a[:, 0, 3]) & (a[:, 3, 3] < a[:, 4, 3])
                       & (a[:, 5, 3] < a[:, 6, 3])), "same-time overlap")
        last = a[:, -1, 3]
        stages.append(tuple(examples(rows, x, prior)
                            for rows in (a[:, :4], a[:, 4:6], a[:, :6], a[:, 6:])))
    return Trial(state, saved, original, old, old_y, stages), support.tolist()


def loss(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    return ((scores.clip(0., 1.)-y)**2).mean(-1)


def summarize(rows: list, weights: np.ndarray) -> dict:
    info = {}
    for a, title in enumerate(ACTIONS):
        sel = np.stack([r["action"] == a for r in rows], axis=1)
        counts = sel.sum(1)
        entry = dict(selections=int(sel.sum()), people=int((counts > 0).sum()))
        if sel.any():
            valid = (weights @ counts) > 0
            for key in ("gain", "exam_gain", "better", "opportunity", "vs_alternative",
                        "vs_reuse", "alt_monitor"):
                chosen = np.stack([r[key] for r in rows], axis=1)*sel
                b = (weights[valid] @ chosen.sum(1))/(weights[valid] @ counts)
                entry[key] = [float(chosen.sum()/sel.sum()), *np.quantile(b, [.025, .975]).tolist()]
            entry["valid_draws"] = int(valid.sum())
        info[title] = entry
    return info


def run(name: str, trial: Trial, weights: np.ndarray) -> tuple[dict, dict]:
    checked(name in (*ARMS, *DIAGNOSTICS), "arm")
    root = trial.root
    n = len(root.clock)
    i = np.arange(n)
    gate = name in MULTI or name == "single"
    fixed = name in ("fixed", "fixed_winner")
    guards = name not in ("free", "carry6", "frozen")
    k = 3 if name in MULTI else 1
    train = 0 if name == "frozen" else 6 if name in ("safe6", "carry6") else 4
    extra = (0. if name == "zero_pair" else .04) if gate else None
    bank = Bank.create(root, k, fixed, extra)
    protected = np.abs(trial.original-.5) >= .05
    ref = forecast(root, 1., trial.old, True)
    risk0 = loss(ref, trial.old_y)
    acc0 = ((ref >= .5) == trial.old_y).mean(1)
    phases, outcomes, records = [], [], []
    for (first, a), (hold, b), (all_six, c), (exam, y) in trial.stages:
        lesson, labels = (all_six, c) if train == 6 else (first, a)
        gains = np.zeros(n)
        chosen = bank.active.copy()
        previous, slots = bank.active.copy(), bank.present.copy()
        actions = np.zeros(n, np.int64)
        paths, changes, alphas = [], [], []
        shadows, calls = [], []
        tic = perf_counter()
        if train:
            incumbent = bank.read(hold).clip(0, 1) if gate else None
            for j in range(k):
                s = bank.shadow(j)
                base = s.mean[:, :lesson.x.shape[2]].copy()
                paths.append(teach(s, PERIODS[j], lesson, labels))
                if guards:
                    alphas.append(protect(s, PERIODS[j], root, trial.anchors, trial.original))
                changes.append(np.linalg.norm(s.mean[:, :base.shape[1]]-base, axis=1))
                if gate:
                    calls.append(forecast(s, PERIODS[j], hold).clip(0., 1.))
                shadows.append(s)
            if gate:
                chosen, actions, monitor = decide(
                    incumbent, np.stack(calls, axis=1), b, bank.active, bank.present)
                gains = np.where(actions == 0, 0., monitor[i, chosen])
            else:
                actions[:] = 1
        update_ms = (perf_counter()-tic)*1000
        # Only now expose future items to a separate counterfactual evaluation.
        before = bank.read(exam)
        tic = perf_counter()
        writes = (bank.commit(shadows, chosen, actions, name in ("fixed", "teach_sleep"))
                  if train else np.zeros((n, k), bool))
        update_ms += (perf_counter()-tic)*1000
        tic = perf_counter()
        test = bank.read(exam)
        query_ms = (perf_counter()-tic)*1000
        old = bank.read(trial.old, True)
        measured = bank.read(trial.anchors, True)
        violation = protected & ((measured-.5)*np.sign(trial.original-.5) < .025-1.e-11)
        checked(not guards or not violation.any(), "old release margin")
        current_loss = loss(test, y)
        exam_gain = loss(before, y)-current_loss
        checked(np.all(np.abs(exam_gain[actions == 0]) < 1.e-12), "freeze changed the current output")
        best = loss(before, y)
        forks = []
        for j, s in enumerate(shadows):
            forks.append(loss(forecast(s, PERIODS[j], exam), y))
            best = np.minimum(best, forks[-1])
        if gate:
            # Remove the winning action class, then repeat the same monitor-based choice.
            # For a frozen incumbent compare with mandatory reuse of the current slot.
            alt, kind, _ = decide(incumbent, np.stack(calls, axis=1), b, previous, slots, actions)
            alt = np.where(actions == 0, previous, alt)
            frozen = (actions != 0) & (kind == 0)
            cascade = np.stack(forks, axis=1)
            alternative = np.where(frozen, loss(before, y), cascade[i, alt])
            alt_monitor = np.where(frozen, 0., monitor[i, alt])
            records.append(dict(action=actions, gain=gains, exam_gain=exam_gain,
                                better=(exam_gain > 1.e-12).astype(float),
                                opportunity=current_loss-best,
                                vs_alternative=alternative-current_loss,
                                vs_reuse=cascade[i, previous]-current_loss,
                                alt_monitor=gains-alt_monitor))
        outcomes.append(dict(brier=current_loss, accuracy=((test >= .5) == y).mean(1),
                             old_delta=loss(old, trial.old_y)-risk0,
                             old_acc_drop=acc0-((old >= .5) == trial.old_y).mean(1),
                             drift=((old >= .5) != (ref >= .5)).mean(1),
                             exam_gain=exam_gain))
        step = np.stack(changes, axis=1) if train else np.zeros((n, 1))
        phases.append(dict(
            brier=float(current_loss.mean()), monitor_gain=float(gains.mean()) if gate else None,
            blinded_gain=float(exam_gain.mean()), choices=np.bincount(actions, minlength=4).tolist(),
            active_by_slot=np.bincount(chosen, minlength=k).tolist(),
            slots=np.bincount(bank.present.sum(1), minlength=4).tolist(),
            resident_per_person=bank.nbytes()/n,
            shadows_per_person=sum(payload(s) for s in shadows)/n,
            path_before_protection=float(np.sum(paths)/n),
            projected=int((np.asarray(alphas) < 1.).sum()),
            violations=int(violation.sum()), committed=int(writes.sum()),
            static_change_per_person=float((writes*step).sum()/n),
            old_increase=float(outcomes[-1]["old_delta"].mean()),
            old_flips=float(outcomes[-1]["drift"].mean()),
            train_ms=update_ms, query_ms=query_ms))
        del shadows
    series = {key: np.stack([r[key] for r in outcomes], axis=1) for key in outcomes[0]}
    values = {key: v.mean(1) for key, v in series.items()}
    values.update({"max_"+key: np.maximum(0., series[key].max(1))
                   for key in ("old_delta", "old_acc_drop", "drift")})
    save = (payload(root)+sum(r.nbytes for r in (trial.anchors.x, trial.anchors.clock,
            trial.anchors.base, trial.original)))/n if guards or k > 1 else 0.
    stats = dict(labels=n*6*(train+2*gate), monitor=n*6*2*gate, updates=n*6*k*train,
                 candidates=n*6*k if train else 0, extra_base_anchor_bytes=save,
                 people=n, anchor_count=int(protected.sum()), old_initial=float(risk0.mean()),
                 old_initial_accuracy=float(acc0.mean()), phases=phases,
                 actions=summarize(records, weights) if gate else None,
                 scores={key: interval(v, weights) for key, v in values.items()})
    return stats, values


def evaluate(trial: Trial) -> dict:
    n = len(trial.root.clock)
    weights = bootstrap(n)
    arms, vectors = {}, {}
    for arm in (*ARMS, *DIAGNOSTICS):
        arms[arm], vectors[arm] = run(arm, trial, weights)
    diff = {arm: {k: interval(v-vectors[arm][k], weights)
                  for k, v in vectors["dynamic"].items()} for arm in (*ARMS[1:], *DIAGNOSTICS)}
    post = {a+"-"+b: {k: interval(v-vectors[b][k], weights) for k, v in vectors[a].items()}
            for a, b in (("teach_sleep", "fixed"), ("fixed_winner", "fixed"))}
    win = all(diff[arm]["brier"][2] < 0 and diff[arm]["max_old_delta"][2] <= .002
              for arm in ("fixed", "safe6"))
    return dict(arms=arms, dynamic_minus=diff, diagnostic_diffs=post, passed=bool(win),
                people=n, first12=84*n,
                positions=PERIODS, actions=ACTIONS, old_rows=n*48, new_rows=n*24,
                first12_features=BASE)


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "plan checksum")
    records, genres = source()
    old, _, later = partitions(records)
    _, prior, _, counts = popularity(old, len(genres), 10)
    x = embedding(old, genres, prior, counts)
    trial, sizes = build(later, x, prior)
    data = evaluate(trial)
    data.update(plan=LOCK, source=SOURCE, data=ARCHIVE, inherited=386655,
                bootstrap=[18154, 5000], support=sizes,
                scripts={str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                         for p in (Path(__file__), ROOT/"mqr/studies/jetty_life.py",
                                   ROOT/"mqr/studies/buoy_natural.py",
                                   ROOT/"experiments/buoy_natural.py",
                                   ROOT/"mqr/studies/harbor_natural.py",
                                   ROOT/"experiments/harbor_natural.py")})
    OUT.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print("Available, pass", sizes, data["passed"])
    for name, stats in data["arms"].items():
        print(name, np.round(stats["scores"]["brier"], 6),
              np.round(stats["scores"]["max_old_delta"], 6))


if __name__ == "__main__":
    main()

