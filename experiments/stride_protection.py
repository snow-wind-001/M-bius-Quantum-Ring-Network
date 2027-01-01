"""Post-hoc E11 intervention on the finite update, conditional on published targets."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.stride_arena import _prefix, draw
from experiments.stride_online import DATA, ROOT, inputs, predecessor
from mqr.studies import stride_language as language
from mqr.studies.factor_student import orthogonal_fit
from mqr.studies.stride_checkpoint import load
from mqr.studies.stride_state import Encoder
from mqr.studies.stride_student import (
    LEFT, RIGHT, K, PAIRS, Student, TARGET, code_row, key, products, required,
)

SEEDS = range(11301, 11333)
MODES = ("factor", "qwen")
ARMS = ("project", "identity", "table")
FRESH = 167_000_000
BOOT = np.random.default_rng(11381).integers(32, size=(10000, 32))
OUTPUT = ROOT/"analysis/results/stride_protection.json"
FORMS = language.FAMILIES
INDEX = {pair: i for i, pair in enumerate(language.PAIRS)}


def ensure(ok: bool, subject: str) -> None:
    if not ok:
        raise ValueError(f"E11 protection mismatch in {subject}")


class SignedTable:
    """One signed 16-bit cell per possible pair of visible words, zero for unbound."""

    def __init__(self) -> None:
        self.words = np.zeros(len(INDEX), dtype=np.int16)

    def publish(self, pair: tuple, code: int) -> None:
        i = INDEX[pair]
        if (type(code) is not int or not 0 < abs(code) <= K or self.words[i]):
            raise ValueError("Expected a new binding and one nonzero signed product")
        self.words[i] = code

    def read(self, pair: tuple) -> int:
        return int(self.words[INDEX[pair]])


def margins(scores: np.ndarray, wanted: np.ndarray) -> dict:
    """[n,21] routed outputs. Bound the intended product gap and intended sign jointly."""
    ensure(scores.shape == (len(wanted), 21) and len(wanted) > 0 and
           np.isfinite(scores).all() and np.all((np.abs(wanted) > 0) & (np.abs(wanted) <= K)),
           "margin arguments")
    ids = np.abs(wanted)-1
    labels = TARGET[ids].copy()
    labels[:, -1] = np.sign(wanted)
    error = np.max(np.abs(scores-labels), axis=1)
    scores_by_pair = scores[:, LEFT]+scores[:, RIGHT]
    preferred = scores_by_pair[np.arange(len(wanted)), ids]
    scores_by_pair[np.arange(len(wanted)), ids] = -np.inf
    gap = preferred-scores_by_pair.max(axis=1)
    direction = scores[:, -1]*np.sign(wanted)
    joint = np.minimum(gap, direction)
    ensure(np.all(joint >= 1.-4.*error-1e-12), "score bound")
    return dict(min_margin=float(joint.min()), bound=float(1.-4.*error.max()),
                certified=float(np.mean(error < .25)), max_error=float(error.max()))


def action_bank(bits: np.ndarray) -> np.ndarray:
    """[321,n]. Signed code indexing yields actions for |bias|<1 and all five slots."""
    x = products(bits)
    ensure(np.all(np.abs(x) == 1), "full writes")
    return np.vstack((np.zeros((1, len(x)), dtype=np.int8), x.T, -x[:, ::-1].T))


def retention(bank: np.ndarray, wanted: np.ndarray, actual: np.ndarray, previous: np.ndarray,
              biases: np.ndarray, slots: set) -> dict:
    """Rows are questions and columns are T, P, H. Never pool students here."""
    ensure(actual.shape == (len(wanted), 3) == biases.shape == previous.shape and
           np.all(np.abs(biases) < 1) and np.all(actual != 0) and len(wanted), "readout")
    baseline = bank[wanted, None, :]
    now = bank[actual]
    code_rate = np.mean(actual != wanted[:, None], axis=0)
    action_rate = np.mean(now != baseline, axis=(0, 2))
    change = np.mean(now != bank[previous])
    invalid = ~np.isin(PAIRS[np.abs(actual)-1]//4, sorted(slots)).all(axis=2)
    # Exact minimum old-action signed score. The atom-dependent residual is +/-1.
    min_score = float(np.min(baseline*(now+biases[:, :, None])))
    out = dict(code=float(code_rate.mean()), action=float(action_rate.mean()),
               code_vs_last=float(np.mean(actual != previous)), action_vs_last=float(change),
               min_signed=min_score, missing=float(invalid.mean()),
               worst_keep=float(np.mean(now == baseline, axis=2).min()))
    for j, form in enumerate(FORMS):
        out[f"code_{form}"] = float(code_rate[j])
        out[f"action_{form}"] = float(action_rate[j])
    return out


def update(student: Student, pair: tuple, rows: np.ndarray, target: int, project: bool) -> dict:
    """Only the null-space projection differs. Both arms retain both old key rows."""
    y = np.stack([code_row(target)]*2)
    constraints = student.c if project else student.c[:0]
    step = orthogonal_fit(student.w, constraints, rows, y)
    student.w += step
    student.bindings[pair] = len(student.codes)
    student.codes.append(target)
    student.c = np.vstack((student.c, rows))
    student.stored |= required(target)
    fit = float(np.max(np.abs(rows @ student.w.T-y)))
    ensure(fit <= 1.e-8, "two new keys")
    return dict(step=float(np.linalg.norm(step)), fit=fit)


def ablate(original: Student, forms: dict, bits: np.ndarray) -> dict:
    """Replay the actual ordered nonzero admissions. No counterfactual re-selection."""
    bank = action_bank(bits)
    path = [(p, d) for p, d in original.ledger.items() if d["code"]]
    n = len(path)
    ensure(n >= 2 and n == len(original.codes), "published prefix")
    wanted = np.array([d["code"] for _, d in path], dtype=int)
    ensure(wanted.tolist() == original.codes, "published codes")
    biases = np.array([[q.bias for q in forms[p]] for p, _ in path])
    routes = []
    for i, (pair, _) in enumerate(path):
        row = []
        for name, q in zip(FORMS, forms[pair], strict=True):
            parsed = key(language.bodies(name, *pair))
            ensure(parsed == pair, "name routing")
            row.append((parsed, q))
            second = np.linalg.norm(np.r_[1., q.cue]-original.c[2*i+1]) < 1e-6
            ensure(second == (name == "P"), "reference key")
        routes.append(row)
    projected = Student(original.parent, original.mode)
    plain = Student(original.parent, original.mode)
    table = SignedTable()
    before, history = {}, {k: [] for k in ARMS}
    for j, (pair, decision) in enumerate(path):
        depth = j+1
        target = decision["code"]
        rows = original.c[2*j:2*j+2]
        ensure(np.array_equal(rows, np.stack([np.r_[1., q.cue] for q in forms[pair][:2]])),
               "registered T/P features")
        table.publish(pair, target)
        for arm, s in (("project", projected), ("identity", plain), ("table", None)):
            if s is not None:
                metrics = update(s, pair, rows, target, arm == "project")
                ensure(sorted(s.stored) == decision["stored"], "locked writes")
                if arm == "project":
                    ensure(abs(metrics["step"]-decision["step"]) <= 1e-8, "original increment")
                codes = np.array([[s.read(p, q) for p, q in route] for route in routes[:depth]])
            else:
                metrics = {"bytes_written": table.words.itemsize}
                codes = np.array([[table.read(p) for p, _ in route] for route in routes[:depth]])
            ensure(np.all(codes[-1] == target) and np.array_equal(codes[:, 0], codes[:, 2]),
                   "new fit or H routing")
            if j:
                metrics.update(retention(bank, wanted[:j], codes[:j], before[arm],
                                         biases[:j], projected.stored))
                metrics["latest_code"] = float(np.mean(codes[:j] == target))
                if s is not None:
                    metrics.update(margins(s.c[:2*j] @ s.w.T, np.repeat(wanted[:j], 2)))
                if arm != "identity":
                    ensure(metrics["code"] == metrics["action"] == 0., "protected publication")
            history[arm].append(metrics)
            before[arm] = codes
    ensure(np.allclose(projected.w, original.w, rtol=0, atol=1.e-8) and
           np.array_equal(projected.c, original.c) and projected.bindings == original.bindings,
           "reconstructed protected student")
    result = dict(ids=[INDEX[p] for p, _ in path], targets=wanted.tolist(),
                  matrix_bytes=original.w.nbytes, keys_bytes=original.c.nbytes,
                  table_bytes=table.words.nbytes, modes={})
    pairs = np.repeat(np.arange(n), 2)
    cosines = original.c[:, 1:] @ original.c[:, 1:].T
    result["mean_other_cue_cosine"] = float(cosines[pairs[:, None] != pairs].mean())
    for arm, s in (("project", projected), ("identity", plain), ("table", None)):
        records = history[arm]
        end = retention(bank, wanted, before[arm], before[arm], biases, original.stored)
        del end["code_vs_last"], end["action_vs_last"]
        if s is not None:
            end.update(margins(s.c @ s.w.T, np.repeat(wanted, 2)))
        summary = {f"end_{k}": v for k, v in end.items()}
        for k in records[-1]:
            summary["mean_"+k] = float(np.mean([r[k] for r in records if k in r]))
        summary.update(last_old_code=records[-1]["code"], last_old_action=records[-1]["action"],
                       max_action=max(r["action"] for r in records[1:]),
                       min_signed=min(r["min_signed"] for r in records[1:]))
        if s is not None:
            summary.update(max_step=max(r["step"] for r in records),
                           max_old_error=max(r["max_error"] for r in records[1:]),
                           min_bound=min(r["bound"] for r in records[1:]))
        fields = list(records[-1])
        result["modes"][arm] = dict(summary=summary, fields=fields,
                                     steps=[[r.get(k) for k in fields] for r in records])
    return result


def panel(seed: int, encoder: Encoder) -> tuple:
    """No labels. Exclude all original training and process/endpoint candidate layouts."""
    offset = seed*10000
    candidates = [*range(540), *range(2000, 6000), *range(9200, 9204)]
    old = {tuple(sorted(_prefix(offset+k)[0])) for k in candidates}
    start = FRESH+100*(seed-11301)
    episodes = [draw(start+j, 12+2*(j % 7)) for j in range(32)]
    layouts = [tuple(sorted(ep.moves[0, :20])) for ep in episodes]
    ensure(len(set(layouts)) == 32 and old.isdisjoint(layouts), "disjoint panel")
    h = sha256()
    for ep in episodes:
        h.update(ep.moves.astype("<i8").tobytes())
    return np.vstack([encoder.encode(ep.moves).bits for ep in episodes]), h.hexdigest()


@lru_cache(maxsize=1)
def assets() -> tuple:
    return inputs()[0], language.questions(), json.loads(
        (ROOT/"analysis/results/stride_replay.json").read_bytes())["logs"]


def study(seed: int) -> dict:
    event, forms, logs = assets()
    ref, = [r for r in logs if r["seed"] == seed]
    parent, root = predecessor(seed-2000, event)
    ensure(ref["root"] == root, "parent")
    bits, panel_digest = panel(seed, Encoder(parent, event))
    out = dict(seed=seed, panel=panel_digest, parent=root)
    for mode in MODES:
        prior, = [r for r in ref["runs"] if r["mode"] == mode]
        end = prior["saved"][-1]
        blob = (DATA/end["file"]).read_bytes()
        ensure(sha256(blob).hexdigest() == end["sha256"], "checkpoint digest")
        student, _ = load(blob, parent, root)
        ensure(student.mode == mode and len(student.codes) == end["accepted"] and
               len(student.ledger) == 45 and not student.attempts, "settled student")
        out[mode] = dict(checkpoint=end["sha256"], paid=student.paid,
                         **ablate(student, forms, bits))
    print(seed, [len(out[mode]["targets"]) for mode in MODES], flush=True)
    return out


def interval(x: np.ndarray) -> list:
    ensure(x.shape == (32,) and np.isfinite(x).all(), "32 seed estimates")
    return [float(x.mean()), *np.quantile(x[BOOT].mean(axis=1), [.025, .975]).tolist()]


def aggregate(students: list) -> dict:
    ensure([s["seed"] for s in students] == list(SEEDS), "student order")
    report = {}
    for mode in MODES:
        data = [s[mode] for s in students]
        by_arm = {}
        for arm in ARMS:
            stats = [r["modes"][arm]["summary"] for r in data]
            by_arm[arm] = {k: np.array([s[k] for s in stats]) for k in stats[0]}
        results = {arm: {k: interval(a) for k, a in values.items()} for arm, values in by_arm.items()}
        for side, ref in (("identity", "project"), ("table", "project")):
            results[side+"-"+ref] = {
                k: interval(a-by_arm[ref][k]) for k, a in by_arm[side].items() if k in by_arm[ref]}
        report[mode] = dict(admissions=sum(len(r["ids"]) for r in data),
                            keys_bytes=interval(np.array([r["keys_bytes"] for r in data])),
                            mean_other_cue_cosine=interval(np.array([r["mean_other_cue_cosine"]
                                                                     for r in data])),
                            max_error=float(by_arm["project"]["max_old_error"].max()),
                            min_bound=float(by_arm["project"]["min_bound"].min()),
                            results=results)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        students = list(workers.map(study, SEEDS))
    report = dict(scope="Post-hoc frozen admissions. Full five-slot writes. Behavior vs first binding.",
                  script=sha256(Path(__file__).read_bytes()).hexdigest(), bootstrap=[11381, 10000],
                  first_layout=FRESH, rows=1024, totals=aggregate(students), students=students)
    OUTPUT.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False)+"\n")
    for mode, summary in report["totals"].items():
        diff = summary["results"]["identity-project"]
        print(mode, {k: diff[k] for k in ("end_code", "end_action", "mean_step")})


if __name__ == "__main__":
    main()
