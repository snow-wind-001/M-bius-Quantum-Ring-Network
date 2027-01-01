"""PenDigits external transfer check for the E12 tracker, without new LLM training."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.readout_pendigits import RULES, dataset, digest, kernel
from experiments.tide_online import DATA, ROOT, STAGES, TRIPLES, curriculum, inputs, predecessor, schedule
from mqr.studies import stride_checkpoint, tide_filter as core, tide_language

PLAN = ROOT/"analysis/tide_pen.md"
LOCK = "e05e68ea2bb819d267b227f852b8389413cfffc05f710016fa215f1ecd79ce3c"
OUT = ROOT/"analysis/results/tide_pen.json"
SEEDS = range(14301, 14333)
ARMS = ("reset", "static", "flat_active", "independent", "filter", "active")
CONTRASTS = (("active", "filter"), ("active", "independent"), ("active", "flat_active"),
             ("active", "reset"), ("filter", "static"), ("active", "static"))
BOOT = np.random.default_rng(14381).integers(32, size=(10000, 32))


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("PenDigits transfer: "+message)


def verify_plan() -> None:
    anchor = b"<!-- END_FIXED_PLAN -->\n"
    head, sep, _ = PLAN.read_bytes().partition(anchor)
    check(sha256(head+sep).hexdigest() == LOCK, "fixed plan changed")


def ring(sequence: np.ndarray) -> np.ndarray:
    """[N,T,D] observations. Shift an initially empty T-cell orthogonal ring each tick."""
    check(sequence.ndim == 3 and sequence.shape[1] > 0, "nonempty history")
    state = np.zeros_like(sequence)
    for tick in sequence.transpose(1, 0, 2):
        state = np.roll(state, 1, axis=1)
        state[:, 0] += tick
    return state[:, ::-1]


@dataclass(frozen=True)
class Reader:
    centers: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, size: int = 512) -> Reader:
        """Only the 16 coordinates and the class of supervised training examples."""
        check(x.shape == (len(y), 16) and 0 < size <= len(y) and y.ndim == 1
              and y.dtype.kind in "iu" and np.all((y >= 0) & (y < 10)), "supervised rows")
        inputs_ = ring(x.reshape(-1, 8, 2)).reshape(-1, 16)
        centers = inputs_[:size].copy()
        phi = kernel(inputs_, centers)
        w = np.linalg.solve(phi.T @ phi+.03*np.eye(size), phi.T @ np.eye(10)[y])
        centers.flags.writeable = w.flags.writeable = False
        return cls(centers, w)

    def predict(self, x: np.ndarray) -> np.ndarray:
        features = ring(x.reshape(-1, 8, 2)).reshape(-1, 16)
        return (kernel(features, self.centers) @ self.weights).argmax(1)


def split(groups: tuple) -> dict:
    train, teach, test, end = groups
    pools = dict(train=train, teach=teach, monitor=test[::2], process=test[1::2], end=end)
    ids = np.concatenate(list(pools.values()))
    check(len(ids) == len(np.unique(ids)) and min(map(len, pools.values())) >= 160,
          "pool overlap or insufficient rows")
    return pools


@lru_cache(maxsize=1)
def data() -> tuple:
    x, digit, groups, meta = dataset(download=False)
    pools = split(groups)
    train = pools["train"]
    reader = Reader.fit(x[train], digit[train])
    pred = np.concatenate([reader.predict(block) for block in np.array_split(x, 16)])
    reports = {}
    for name, ids in pools.items():
        y = RULES[:, digit[ids]]
        z = RULES[:, pred[ids]]
        reports[name] = dict(count=len(ids), ids=digest(ids), accuracy=float(np.mean(digit[ids] == pred[ids])),
                             attribute=(y == z).mean(1).tolist(), balance=(y > 0).mean(1).tolist(),
                             correlation=float(np.corrcoef(y[:2])[0, 1]))
    info = dict(dataset=meta, reader_labels=len(train), centers=len(reader.centers),
                frozen_bytes=reader.centers.nbytes+reader.weights.nbytes,
                trajectory_bytes=16*x.itemsize, history_bytes=20,
                predictions=digest(pred), pools=reports)
    return pools, digit, pred, info


def sample(pool: np.ndarray, rng: np.random.Generator, windows: int) -> np.ndarray:
    """No digit labels and no quality filter. Reuse is allowed only across windows."""
    return np.stack([rng.choice(pool, (32, 5), replace=False) for _ in range(windows)])


def manifests(pools: dict, seed: int) -> tuple:
    train, monitor, process, end = [
        sample(pools[k], np.random.default_rng([seed, 1411, j]), n)
        for j, (k, n) in enumerate((("teach", 64*8), ("monitor", 64*4), ("process", 16), ("end", 32)))]
    lessons = np.concatenate((train.reshape(64, 8, 32, 5), monitor.reshape(64, 4, 32, 5)), axis=1)
    draw = np.random.default_rng([seed, 1412])
    lotteries = np.stack([np.sort(draw.choice(32, 2, replace=False)) for _ in range(64*12)])
    return lessons, process.reshape(-1, 5), end.reshape(-1, 5), lotteries.reshape(64, 12, 2)


def bridge(base, forms: list) -> np.ndarray:
    """Public E7 prompts only. Canonical BU, BR, WU, WR -> predecessor atom columns."""
    ids = []
    for k in (0, 2, 1, 3):
        slot, exact = base.retrieve(forms[0][k])
        check(exact and slot in base.atoms, "E7 atom is not registered")
        ids.append(base.atoms.index(slot))
    check(sorted(ids) == [0, 1, 2, 3], "four distinct atom channels required")
    return np.array(ids)


def observe(ids: np.ndarray, pred: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Expose just the signed predictions in the old student's atom order."""
    check(ids.shape[-1] == 5 and sorted(columns.tolist()) == [0, 1, 2, 3], "observation axes")
    x = np.empty((*ids.shape, 4), dtype=np.int8)
    x[..., columns] = RULES.T[pred[ids]]
    return ring(x.reshape(-1, 5, 4)).reshape(x.shape)


def targets(ids: np.ndarray, digit: np.ndarray, rule: tuple) -> np.ndarray:
    """Evaluator-only signed target, derived from true digit labels at three positions."""
    a, b, c, sign = rule
    check(len({k//2 for k in (a, b, c)}) == 3 and 0 <= min(a, b, c) <= max(a, b, c) < 10
          and sign in (-1, 1), "three distinct intervals")
    return sign*np.prod([RULES[k % 2, digit[ids[..., k//2]]] for k in (a, b, c)], axis=0)


def oracle(rule: tuple, columns: np.ndarray) -> int:
    """Only for post-stream scoring, including perception error on purchased rows."""
    x = tuple(sorted(4*(k//2)+columns[k % 2] for k in rule[:3]))
    return int(rule[-1]*(1+core.INDEX[x]))


def lesson(tracker: core.Tracker, ref: np.ndarray, bits: np.ndarray, lottery: np.ndarray,
           labels: np.ndarray, biases: tuple) -> dict:
    """Exactly eight teaching windows followed by eight separate confirmation verdicts."""
    trial = tracker.start(ref)
    trace, online = [], 0
    for j in range(8):
        residual, ids = trial.offer(bits[j], lottery[j])
        action = np.where(biases[0]+residual >= 0, 1, -1)
        correct = action[ids] == labels[j, ids]
        trial.feedback(np.where(correct, action[ids], -action[ids]))
        trace.append([trial.n, trial.code, ids.tolist(), action[ids].tolist(), correct.tolist()])
        online += int(np.sum(action == labels[j]))
    tracker.finish(trial)
    chosen = trial.code
    valid = bits[8:][np.arange(4)[:, None], lottery[8:]].reshape(8, 5, 4)
    pred = core.value(core.products(valid), chosen)
    decision = np.where(biases[1]+pred >= 0, 1, -1)
    truth = labels[8:][np.arange(4)[:, None], lottery[8:]].ravel()
    hits = int(np.sum(decision == truth))
    frozen = int(np.sum((biases[1] >= 0) == (truth > 0)))
    eligible = bool(trial.hits*8 >= 7*trial.n and hits >= 7 and hits > frozen)
    check(trial.n == sum(len(row[2]) for row in trace) and 2 <= trial.n <= 16 and chosen != 0,
          "teaching charges")
    return dict(trace=trace, paid=trial.n+8, candidate=chosen, code=chosen if eligible else 0,
                hits=trial.hits, monitor=hits, frozen=frozen, monitor_actions=decision.tolist(),
                monitor_verdicts=(decision == truth).tolist(), online=online/256,
                confidence=trial.confidence)


def score(row: dict, true_code: int, train_error: np.ndarray, process: tuple, endpoint: tuple,
          bias: float) -> None:
    """Called only after the trackers have all finished. No feedback from either panel."""
    exam, target = endpoint
    x, y = process

    def accuracy(bank: np.ndarray, truth: np.ndarray, code: int) -> float:
        return float(np.mean((core.value(bank, code)+bias >= 0) == (truth > 0)))

    n80 = next((n for n, c, *_ in row["trace"] if accuracy(x, y, c) >= .8), None)
    achieved = accuracy(exam, target, row["code"])
    ok = bool(row["code"] and achieved >= .9)
    paid_errors = sum(int(train_error[j, trace[2]].sum()) for j, trace in enumerate(row["trace"]))
    row.update(published=bool(row["code"]), qualified=ok, false_release=bool(row["code"] and not ok),
               score=achieved, candidate_score=accuracy(exam, target, row["candidate"]),
               identified=row["candidate"] == true_code, oracle=accuracy(exam, target, true_code),
               cost=row["paid"] if ok else 24, n80=n80, capped=n80 or 16, reached=n80 is not None,
               paid_errors=paid_errors, all_errors=int(train_error.sum()))


@lru_cache(maxsize=1)
def previous() -> tuple:
    event, forms = inputs()
    logs = json.loads((ROOT/"analysis/results/stride_replay.json").read_bytes())["logs"]
    return event, forms, tide_language.questions(), {row["seed"]: row for row in logs}


def parent_info(seed: int) -> tuple:
    event, forms, prompts, logs = previous()
    source = seed-3000
    old, root = predecessor(source-2000, event)
    raw = (DATA/f"stride_{source}_qwen_40.e11").read_bytes()
    ref, = [s for s in logs[source]["runs"] if s["mode"] == "qwen"]
    check(sha256(raw).hexdigest() == ref["saved"][-1]["sha256"], "prior checkpoint")
    student, _ = stride_checkpoint.load(raw, old, root)
    votes = student.counts
    check(np.all((votes == votes.max(axis=1, keepdims=True)).sum(1) == 1), "ambiguous prior")
    cols = bridge(old.source.book.base, forms)
    words = votes.argmax(1)
    history = dict(source=source, digest=sha256(raw).hexdigest(), prior_paid=logs[source]["base_paid"]+
                   student.paid, columns=cols.tolist(), votes=words.tolist())
    return cols, words, prompts, history


def study(seed: int) -> dict:
    pools, digit, pred, _ = data()
    columns, words, prompts, metadata = parent_info(seed)
    ids, rules, perms = schedule(seed-1000)
    lessons, test, endpoint, lottery = manifests(pools, seed)
    features = observe(lessons, pred, columns)
    labels = [targets(w, digit, rule) for w, rule in zip(lessons, rules, strict=True)]
    triples = [TRIPLES[i] for i in ids]
    refs = [words[list(triple)] for triple in triples]
    biases = [tuple(q.bias for q in prompts[t][:2]) for t in triples]
    streams = {}
    for mode in ARMS:
        tracker = core.Tracker(mode)
        streams[mode] = [lesson(tracker, refs[k], features[k], lottery[k], labels[k], biases[k])
                         for k in range(64)]
        check(tracker.finished == 64 and tracker.busy is None, "open question")

    # No learner is called again. True semantic axes are derived only in the evaluator.
    original = curriculum(seed-3000)[0]
    correct = [4*(a//2)+columns[a % 2] for a in original]
    process_x = core.products(observe(test, pred, columns))
    end_x = core.products(observe(endpoint, pred, columns))
    for j, rule in enumerate(rules):
        process = process_x, targets(test, digit, rule)
        end = end_x, targets(endpoint, digit, rule)
        truth = oracle(rule, columns)
        check(np.array_equal(core.value(end_x, truth), targets(endpoint, pred, rule)), "bridge sign")
        error = targets(lessons[j, :8], pred, rule) != labels[j][:8]
        for mode in ARMS:
            score(streams[mode][j], truth, error, process, end, biases[j][0])
    hashes = {k: digest(v) for k, v in (("teach", lessons[:, :8]), ("monitor", lessons[:, 8:]),
                                        ("process", test), ("endpoint", endpoint), ("lottery", lottery))}
    print(seed, [sum(row["paid"] for row in series) for series in streams.values()], flush=True)
    return dict(seed=seed, hashes=hashes, teacher_ids=ids, rules=rules, permutations=perms,
                bridge_hits=int(np.sum(correct == words)), parent=metadata, runs=streams)


FIELDS = ("paid", "cost", "qualified", "score", "candidate_score", "published", "false_release",
          "identified", "reached", "capped", "oracle", "online", "noise_paid", "noise_all")


def describe(rows: list) -> dict:
    out = {name: float(np.mean([r[name] for r in rows])) for name in FIELDS[:-2]}
    out["noise_paid"] = sum(r["paid_errors"] for r in rows)/sum(r["paid"]-8 for r in rows)
    out["noise_all"] = sum(r["all_errors"] for r in rows)/(len(rows)*256)
    return out


def interval(x: np.ndarray) -> list:
    check(x.shape == (32,) and np.isfinite(x).all(), "paired students")
    return [float(x.mean()), *np.quantile(x[BOOT].mean(axis=1), [.025, .975]).tolist()]


def summarize(students: list) -> dict:
    check([s["seed"] for s in students] == list(SEEDS), "seed coverage")
    windows = {"all": range(64), **{f"{j+1}{label}": range(8*j, 8*j+8)
                                   for j, label in enumerate(STAGES)}}
    changed = [i for i in range(1, 64) if STAGES[i//8] != STAGES[(i-1)//8]]
    windows["first_post_change"] = changed
    windows["rest"] = [i for i in range(8, 64) if i not in changed]
    result = {}
    for label, ix in windows.items():
        arrays = {}
        for arm in ARMS:
            series = [describe([s["runs"][arm][i] for i in ix]) for s in students]
            arrays[arm] = {k: np.array([s[k] for s in series]) for k in FIELDS}
        summaries = {arm: {k: interval(a) for k, a in cols.items()} for arm, cols in arrays.items()}
        diff = {}
        for a, b in CONTRASTS:
            d = {k: interval(arrays[a][k]-arrays[b][k]) for k in FIELDS}
            d["pass"] = bool(d["paid"][2] < 0 and d["cost"][2] < 0 and d["qualified"][1] > -.05)
            diff[a+"-"+b] = d
        result[label] = dict(arms=summaries, contrasts=diff)
    counts = {}
    for arm in ARMS:
        rows = [r for s in students for r in s["runs"][arm]]
        counts[arm] = {k: sum(r[k] for r in rows) for k in
                       ("paid", "qualified", "published", "false_release", "reached", "identified")}
        counts[arm]["monitor"] = len(rows)*8
    return dict(stats=result, counts=counts, bridge_hits=sum(s["bridge_hits"] for s in students),
                previous_paid=sum(s["parent"]["prior_paid"] for s in students))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    options = parser.parse_args()
    verify_plan()
    info = data()[-1]
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        students = list(pool.map(study, SEEDS))
    files = (Path(__file__), Path(core.__file__), ROOT/"experiments/tide_online.py",
             ROOT/"experiments/readout_pendigits.py", tide_language.CACHE)
    result = dict(plan=LOCK, implementation={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                  bootstrap=[14381, 10000], data=info, summary=summarize(students), students=students)
    OUT.write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
    print(result["summary"]["counts"])


if __name__ == "__main__":
    main()
