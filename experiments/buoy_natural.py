"""E14 causal continuation in six windows of the offline MovieLens 1M ledger."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.harbor_natural import (
    ARCHIVE, OUT as E13, ROOT, SOURCE, embedding, partitions, popularity, source,
)
from mqr.studies.buoy_natural import State, adapt, history, spacing
from mqr.studies.harbor_natural import checked, personalize, predict

PLAN = ROOT/"analysis/buoy_natural_plan.md"
LOCK = "40b0c4403999a0d841b7a887df2f6e9e4173d24dc4f30e7d3deb62b0e456e901"
OUT = ROOT/"analysis/results/buoy_natural.json"
GRID = (0, 2, 4, 6, 8)
BASE = (.15, .04, .16, .08, 120.)
SIMPLE = {"bias4": (.15, 0., 0., 0., 120.), "equal4": (.15, .15, .15, 0., 120.),
          "static4": (.15, .04, .16, 0., 120.)}
NAMES = ("carry4", "reset4", "reset8", "carry8", *SIMPLE, "random4", "last4",
         "forget_cov", "forget_mean", "item", "frozen", "always4", "always6", "falling")


@dataclass(frozen=True)
class Phase:
    """Per-person support and future query movie IDs, clocks and labels."""
    movies: np.ndarray
    time: np.ndarray
    y: np.ndarray
    target: np.ndarray
    after: np.ndarray
    outcome: np.ndarray


def split(u: np.ndarray, stages: int = 6) -> list:
    """Greedy 8+4 records. Ties across any support/test or phase boundary are discarded."""
    checked(np.all(np.diff(u[:, 3]) >= 0), "chronological records")
    out = []
    current = u
    while len(current) >= 8 and len(out) < stages:
        past = current[:8]
        later = current[current[:, 3] > past[-1, 3]]
        if len(later) < 4:
            break
        q = later[:4]
        if len(out) >= 3:
            previous = u[u[:, 3] > u[15, 3]][:16]
            checked(len(previous) == 16 and q[0, 3] > previous[-1, 3], "E13 test overlap")
        out.append(np.concatenate((past, q)))
        current = later[later[:, 3] > q[-1, 3]]
    return out


def batches(users: list, stages: int = 6) -> list[Phase]:
    """Group available users by duration for vectorization only. Never expose lengths to models."""
    streams = sorted((split(u, stages) for u in users), key=len, reverse=True)
    result = []
    for j in range(stages):
        records = np.stack([s[j] for s in streams if j < len(s)])
        p, q = records[:, :8], records[:, 8:]
        checked((p[:, -1, 3] < q[:, 0, 3]).all()
                and (not result or (p[:, 0, 3] > result[-1].after[:len(p), -1]).all()),
                "no same-second leakage")
        result.append(Phase(p[:, :, 1], p[:, :, 3], (p[:, :, 2] >= 4).astype(float),
                            q[:, :, 1], q[:, :, 3], (q[:, :, 2] >= 4).astype(float)))
    return result


def selection(name: str, j: int, random: np.ndarray) -> np.ndarray:
    """Masks fixed without seeing a future movie or any rating."""
    n = len(random)
    if name == "item":
        k = 0
    elif name in ("always4", "always6"):
        k = int(name[-1])
    elif j < 3 or name in ("reset8", "carry8"):
        k = 8
    elif name == "frozen":
        k = 0
    elif name == "falling":
        k = (6, 4, 2)[j-3]
    elif name == "random4":
        return random.copy()
    elif name == "last4":
        return np.broadcast_to(np.arange(8) >= 4, (n, 8))
    else:
        checked(name in NAMES, "known policy")
        k = 4
    return np.broadcast_to(spacing(k), (n, 8))


def marks(p: Phase, x: np.ndarray, prior: np.ndarray, take: np.ndarray) -> np.ndarray:
    """Only accessed labels are the paid support rows."""
    paid = p.y[take]-prior[p.movies[take]]
    h = history(x[p.movies], p.time, take, paid)
    checked(np.array_equal(h[:, :, :-3], x[p.movies])
            and np.array_equal(h[:, :, -3], p.time)
            and np.array_equal(h[:, :, -1], take)
            and np.array_equal(h[:, :, -2][take], paid), "array storage control")
    return h


def crop(past: State | None, n: int) -> State | None:
    if past is None:
        return None
    return State(past.mean[:n], past.cov[:n], past.clock[:n])


def readout(s: State, p: Phase, prior: np.ndarray, x: np.ndarray, params: tuple) -> np.ndarray:
    dt = p.after-s.clock[:, None]
    checked((dt > 0).all(), "query strictly later")
    return predict(s.mean, x[p.target], prior[p.target], dt, params)


def stream(name: str, phases: list[Phase], prior: np.ndarray, x: np.ndarray,
           lotteries: list) -> tuple:
    scores, starts, logs, buffers = [], [], [], []
    n = len(phases[-1].y)
    past = None
    params = SIMPLE.get(name, BASE)
    for j, (p, lottery) in enumerate(zip(phases, lotteries, strict=True)):
        mask = selection(name, j, lottery)
        paid = marks(p, x, prior, mask)
        old = None if name.startswith("reset") else crop(past, len(p.y))
        if name == "carry4":
            starts.append(old)
        remove = name[7:] if j >= 3 and name.startswith("forget_") else "none"
        past, _ = adapt(paid, params, old, remove)
        scores.append(readout(past, p, prior, x, params))
        exact, cost = adapt(paid[:n], params, crop(old, n), remove)
        checked(np.allclose(exact.mean, past.mean[:n], rtol=0., atol=1.e-12),
                "availability changed model")
        cost.update(per_person=int(mask[0].sum()), available_paid=int(mask.sum()))
        if name == "carry4":
            buffers.append(paid[:n])
            check = personalize(np.concatenate(buffers, axis=1), params)
            error = float(np.max(np.abs(check-past.mean[:n])))
            checked(error < 1.e-10, "batch kernel mismatch")
            cost["batch_error"] = error
        logs.append(cost)
    return scores, starts, logs


def interval(x: np.ndarray, weights: np.ndarray) -> list:
    return [float(x.mean()), *np.quantile(weights @ x, [.025, .975]).tolist()]


def bootstrap(n: int) -> np.ndarray:
    return np.random.default_rng(18154).multinomial(n, np.full(n, 1/n), size=5000)/n


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    return {"brier": (pred-y)**2, "accuracy": ((pred >= .5) == y).astype(float)}


def assess(predictions: dict, target: np.ndarray, user_masks: dict) -> dict:
    """Aggregate across people, preserving all phases for each bootstrap draw."""
    result = {}
    for cohort, mask in user_masks.items():
        counts = mask.sum((1, 2))
        eligible = counts > 0
        weights = bootstrap(int(eligible.sum()))
        values = {}
        for name, result_p in predictions.items():
            values[name] = {m: (a*mask).sum((1, 2))[eligible]/counts[eligible]
                            for m, a in metrics(result_p, target).items()}
        arms = {k: {m: interval(a, weights) for m, a in scores.items()}
                for k, scores in values.items()}
        pairs = [("carry4", k) for k in values if k != "carry4"]
        pairs.extend((("falling", "always6"), ("falling", "carry8"), ("always4", "carry8")))
        paired = {a+"-"+b: {m: interval(v-values[b][m], weights) for m, v in values[a].items()}
                  for a, b in pairs}
        result[cohort] = dict(users=int(eligible.sum()), targets=int(counts.sum()),
                              arms=arms, paired=paired)
    return result


def curves(phases: list, prior: np.ndarray, x: np.ndarray, starts: list) -> list:
    n = len(phases[-1].y)
    weights = bootstrap(n)
    output = []
    for p, start in zip(phases, starts, strict=True):
        all_scores = {}
        for k in GRID:
            mask = np.broadcast_to(spacing(k), p.y.shape)
            paid = marks(p, x, prior, mask)
            for mode, old in (("carry", start), ("reset", None)):
                model, _ = adapt(paid, BASE, old)
                q = readout(model, p, prior, x, BASE)
                all_scores[mode+str(k)] = ((q[:n]-p.outcome[:n])**2).mean(1)
        ref = all_scores["reset8"]
        threshold = float(ref.mean()+.002)
        output.append(dict(reference_plus_margin=threshold,
            point_min={mode: next((k for k in GRID if all_scores[mode+str(k)].mean() <= threshold),
                                  None) for mode in ("carry", "reset")},
            grid={k: dict(brier=interval(s, weights), versus_reset8=interval(s-ref, weights))
                  for k, s in all_scores.items()}))
    return output


def evaluate(phases: list, prior: np.ndarray, x: np.ndarray, genres: np.ndarray) -> dict:
    n = len(phases[-1].y)
    rng = np.random.default_rng(18155)
    lotteries = []
    for p in phases:
        early = rng.random((len(p.y), 4)) < .5
        lotteries.append(np.stack((early, ~early), axis=2).reshape(-1, 8))
    predictions, costs, by_phase = {}, {}, {}
    diagnostic = []
    for name in NAMES:
        trial, starts, logs = stream(name, phases, prior, x, lotteries)
        if name == "carry4":
            diagnostic = curves(phases, prior, x, starts)
        by_phase[name] = [dict(
            available={k: float(v.mean()) for k, v in metrics(q, p.outcome).items()},
            complete={k: float(v.mean()) for k, v in metrics(q[:n], p.outcome[:n]).items()})
            for p, q in zip(phases, trial, strict=True)]
        predictions[name] = np.stack([q[:n] for q in trial[3:]], axis=1)
        costs[name] = dict(total=sum(r["paid"] for r in logs),
                           later=sum(r["paid"] for r in logs[3:]),
                           per_person=sum(r["per_person"] for r in logs), phases=logs)
    target = np.stack([p.outcome[:n] for p in phases[3:]], axis=1)
    membership = (genres > 0).astype(np.int64) @ (1 << np.arange(genres.shape[1]))
    past = membership[np.column_stack([p.movies[:n] for p in phases[:3]])]
    later = membership[np.stack([p.target[:n] for p in phases[3:]], axis=1)]
    seen = (past[:, None, None, :] == later[:, :, :, None]).any(3)
    scores = assess(predictions, target, {"all": np.ones_like(seen), "seen": seen, "new": ~seen})
    paired = scores["all"]["paired"]
    better = paired["carry4-reset4"]["brier"][2] < 0
    efficient = better and paired["carry4-reset8"]["brier"][2] < .002
    full = efficient and paired["carry4-carry8"]["brier"][2] < .002
    return dict(available=[len(p.y) for p in phases], users=n, blind=n*6*4, main=n*3*4,
                by_phase=by_phase, scores=scores, costs=costs, curves=diagnostic,
                later_half_v_reset=bool(efficient), later_half_v_full=bool(full),
                memory=dict(state_bytes=(28**2+28+1)*8, marks_bytes=8*30*8))


def main() -> None:
    checked(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "plan checksum")
    origin = json.loads(E13.read_text())
    records, genres = source()
    old, _, later = partitions(records)
    prior_info = origin["training"]
    checked(prior_info["paid"] == len(old) == 354694
            and origin["development"]["tuned_labels"] == 31961
            and tuple(prior_info["params"]["ring"]) == BASE
            and prior_info["pseudocount"] == 10 and origin["data"] == ARCHIVE, "E13 carry-over")
    _, prior, _, counts = popularity(old, len(genres), 10)
    x = embedding(old, genres, prior, counts)
    phases = batches(later)
    checked(len(phases[-1].y) == 980, "survivor count")
    report = evaluate(phases, prior, x, genres)
    report.update(plan=LOCK, source=SOURCE, data=ARCHIVE, inherited=386655,
                  bootstrap=[18154, 5000], ring=BASE, controls=SIMPLE,
                  scripts={str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__), ROOT/"mqr/studies/buoy_natural.py",
                                     ROOT/"mqr/studies/harbor_natural.py",
                                     ROOT/"experiments/harbor_natural.py", E13)})
    OUT.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    print("Relative to reset, then full", report["later_half_v_reset"], report["later_half_v_full"])
    for k, item in report["scores"]["all"]["paired"].items():
        print(k, np.round(item["brier"], 6))


if __name__ == "__main__":
    main()
