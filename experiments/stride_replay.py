"""Verify E11 orders, gameplay and endpoints. Export only settled paid-row receipts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from types import SimpleNamespace

import numpy as np

from experiments.stride_arena import draw
from experiments.stride_online import DATA, PLAN, ROOT, inputs, predecessor
from mqr.studies import orbit_language as old, stride_language as language
from mqr.studies.stride_checkpoint import dump, load, receipt, write
from mqr.studies.stride_state import Encoder
from mqr.studies.stride_student import Student

SEEDS = range(11301, 11333)
MODES = ("factor", "qwen")
PAIRS = list(combinations(range(10), 2))
TERMS = [(u, v) for u, v in combinations(range(20), 2) if u//4 != v//4]
OUTPUT = ROOT/"analysis/results/stride_replay.json"


def verify(ok: bool, message: object) -> None:
    if not ok:
        raise ValueError(f"E11 replay mismatch at {message}")


def match(ref: object, actual: object, context: str) -> None:
    """Require all fields. Permit small numerical variation in fitted coefficients."""
    if isinstance(ref, dict):
        verify(isinstance(actual, dict) and ref.keys() == actual.keys(), context)
        for k in ref:
            match(ref[k], actual[k], f"{context}.{k}")
    elif isinstance(ref, float):
        verify(abs(ref-actual) <= 1.e-10, context)
    else:
        verify(type(ref) is type(actual) and ref == actual, context)


def packed(row: np.ndarray) -> str:
    return np.packbits(row > 0).tobytes().hex()


def curriculum(seed: int, record: dict) -> None:
    rng = np.random.default_rng([seed, 11101])
    ids = rng.permutation(10).tolist()
    rules = [[ids[a], ids[b], 0 if ids[a]//2 == ids[b]//2 else int(rng.choice([-1, 1]))]
             for a, b in PAIRS]
    good = rng.permutation(np.flatnonzero(np.array(rules)[:, 2])).reshape(5, 8).tolist()
    bad = rng.permutation(np.flatnonzero(np.array(rules)[:, 2] == 0)).tolist()
    for k in range(4):
        good[k].extend(bad[k::4])
    orders = [[rng.permutation(group).tolist() for _ in range(12)] for group in good]
    for key, obj in zip(("mapping", "rules", "groups", "orders"), (ids, rules, good, orders)):
        verify(obj == record[key], (seed, key))


def truth(ep) -> np.ndarray:
    """Use played points for evaluation independent of arena truth annotations."""
    first = ep.moves[:, :20].reshape(32, 5, 4)[:, :, :2]
    bits = np.stack([first//10 >= 5, first % 10 >= 5], axis=-1).reshape(32, 5, 4)
    y = np.where(bits, 1, -1)
    verify(np.array_equal(ep.truth, y), "arena labels")
    verify(len(np.unique(y[:, :, 0], axis=0)) == 32, "incomplete intervention")
    return y[:, :, :2].reshape(32, 10)


def labels(x: np.ndarray, rule: list, seed: int) -> np.ndarray:
    a, b, polarity = rule
    if polarity:
        return polarity*x[:, a]*x[:, b]
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation([-1]*16+[1]*16) for _ in range(len(x)//32)])


def panel(seed: int, block: int, encoder: Encoder, rules: list, layouts: list) -> tuple:
    seen, features, targets = set(), [], []
    for j in range(2000):
        ep = draw(seed*10000+block*2000+j, 12+2*(j % 7))
        x = truth(ep)
        direction = tuple((x[0, ::2] == x[0, 1::2]).tolist())
        if (block == 1 and sum(direction) % 2) or direction in seen:
            continue
        seen.add(direction)
        layouts.append(tuple(sorted(ep.moves[0, :20])))
        features.append(encoder.encode(ep.moves).bits)
        targets.append(x)
        if len(seen) == 16*block:
            break
    verify(len(seen) == 16*block, "directions")
    y = np.vstack(targets)
    return np.vstack(features), [labels(y, r, seed*10000+8800+i) for i, r in enumerate(rules)]


def response(bits: np.ndarray, code: int) -> np.ndarray:
    if not code:
        return np.zeros(len(bits), dtype=int)
    a, b = TERMS[abs(code)-1]
    return np.sign(code)*bits[:, a//4, a % 4]*bits[:, b//4, b % 4]


def grade(s: Student, item: dict, stage: int, process: tuple, final: tuple, prompts: list) -> None:
    i = item["pair"]
    trace = item["trace"]
    decision = s.ledger[PAIRS[i]]
    curve = [(r["n"], float(np.mean(response(process[0], r["code"]) == process[1][i])))
             for r in trace[:8]]
    n80 = next((n for n, score in curve if score >= .8), None)
    code = decision["code"]
    residual = response(final[0], code)
    signed = np.where(residual+prompts[i][0][1].bias >= 0, 1, -1)
    score = float(np.mean(signed == final[1][i]))
    success = bool(code and score >= .90)
    expected = dict(pair=i, stage=stage, paid=decision["paid"], cost=decision["paid"] if success else 24,
                    qualified=success, score=score, code=code, published=bool(code), after2=curve[0][1],
                    reached=n80 is not None, n80=n80, capped=n80 or 16, action=decision["action"],
                    positive=packed(residual))
    match({k: v for k, v in item.items() if k != "trace"}, expected, f"{s.mode}.{i}.grade")


def primary(s: Student, ep, frame, target: np.ndarray, lottery: np.ndarray, prompt: tuple,
            axis: int, forms: list, receipts: list) -> dict:
    body, q = prompt
    a, rows = s.offer(frame.bits, body, q, lottery)
    board = ep.fork()
    board.play(a)
    branch, _ = board.reply()
    b = np.empty_like(a)
    for k in (0, 1):
        where = branch == k
        if where.any():
            z = s.parent.source.book.score(frame.base[where], forms[0][2*axis+k])
            b[where] = np.where(z >= 0, 1, -1)
    board.finish(b)
    mask = np.zeros(32, dtype=bool)
    mask[rows] = True
    verdict = board.feedback(target, mask)
    verify(board.complete == 32 and board.paid == len(rows) and
           verdict == (a[rows] == target[rows]).tolist(), "settlement")
    result = s.feedback(verdict)
    receipts.append(receipt(body, q, frame.bits, lottery, a, rows, verdict))
    return dict(**result, answers=a[rows].tolist(), rows=rows.tolist(), actions=packed(a),
                second=packed(b), online=int(np.sum(a == target)), correct=verdict)


def restore(s: Student, root: str, receipts: list, seed: int, count: int, test: tuple,
            prompts: list, fresh: tuple) -> tuple:
    """Validate on disk and actually continue with the reconstructed student."""
    path = DATA/f"stride_{seed}_{s.mode}_{count}.e11"
    payload = dump(s, root, receipts)
    if not path.exists():
        write(path, payload)
    blob = path.read_bytes()
    verify(not path.is_symlink() and blob == payload, path.name)
    after, rows = load(blob, s.parent, root)
    verify(len(after.ledger) == count+5 and not after.attempts and rows == receipts, "resume")
    frame, comparisons = fresh
    old_counts = dict.fromkeys(old.FAMILIES, 0)
    for form, body, q, expected in comparisons:
        actual = after.answer(frame, body, q)
        verify(np.array_equal(actual, expected), (path.name, form, body))
        old_counts[form] += len(actual)
    endpoint = SimpleNamespace(bits=test[0])
    for pair, item in after.ledger.items():
        i = PAIRS.index(pair)
        residual = response(test[0], item["code"])
        for body, q in prompts[i]:
            verify(np.array_equal(after.answer(endpoint, body, q), q.bias+residual),
                   (path.name, "protected", pair, body))
    summary = dict(file=path.name, sha256=sha256(blob).hexdigest(), bytes=len(blob), windows=len(rows),
                   paid=after.paid, monitor=len(after.ledger)*8, accepted=len(after.codes),
                   frozen=len(after.ledger)-len(after.codes), slots=sorted(after.stored),
                   anchor_error=after.check(), old_scores=old_counts, old_differences=0,
                   endpoint_scores=len(after.ledger)*3*len(test[0]))
    return after, rows, summary


@lru_cache(maxsize=1)
def caches() -> tuple:
    event, forms = inputs()
    return event, forms, language.questions(), old.questions()


def replay(seed: int) -> dict:
    raw = (DATA/f"stride_{seed}.json").read_bytes()
    log = json.loads(raw)
    event, forms, questions, previous = caches()
    parent, root = predecessor(seed-2000, event)
    base = parent.source.book.base
    old_paid = (base.paid+base.follow_paid+parent.source.book.paid+parent.source.paid+
                sum(z["paid"] for z in parent.ledger))
    verify((log["seed"], log["source"], log["root"], log["base_paid"], log["plan"]) ==
           (seed, seed-2000, root, old_paid, sha256(PLAN.read_bytes()).hexdigest()), "source")
    curriculum(seed, log)
    prompts = [[(language.bodies(f, *pair), q) for f, q in zip(language.FAMILIES, questions[pair])]
               for pair in PAIRS]
    encoder = Encoder(parent, event)
    layouts, training = [], {}
    for i, rule in enumerate(log["rules"]):
        for j in range(12):
            ep = draw(seed*10000+i*12+j, 2*(j % 6))
            y = labels(truth(ep), rule, seed*10000+7000+i*12+j)
            lottery = np.sort(np.random.default_rng([seed, 119, i, j]).choice(32, 2, replace=False))
            layouts.append(tuple(sorted(ep.moves[0, :20])))
            training[i, j] = ep, encoder.encode(ep.moves), y, lottery
    process, final = [panel(seed, k, encoder, log["rules"], layouts) for k in (1, 2)]
    verify([packed(y) for y in final[1]] == log["truth"], "endpoint labels")
    verify(sha256(np.array(layouts, dtype="<i8").tobytes()).hexdigest() == log["layout_digest"],
           "layout order")
    exams = [draw(seed*10000+9200+k, 24) for k in range(4)]
    layouts.extend(tuple(sorted(ep.moves[0, :20])) for ep in exams)
    verify(len(set(layouts)) == len(layouts) == 592, "unseen physical layouts")
    history = np.vstack([ep.moves for ep in exams])
    frame = encoder.encode(history)
    old_frame = encoder.old.encode(history, (0, 1, 2), compact=True)
    verify(all(np.array_equal(getattr(frame.old, attr), getattr(old_frame, attr))
               for attr in ("bits", "packed", "base")), "old write path")
    original = []
    for i, queries in previous.items():
        for f, q in zip(old.FAMILIES, queries):
            body = old.bodies(f, i)
            original.append((f, body, q, parent.respond(old_frame, q, body).copy()))

    out = []
    for mode in MODES:
        run, = [r for r in log["runs"] if r["mode"] == mode]
        items = {row["pair"]: row for row in run["lessons"]}
        verify([row["pair"] for row in run["lessons"]] ==
               [i for group in log["orders"] for i in group[-1]], "lesson release order")
        s = Student(parent, mode)
        receipts, saved = [], []
        for stage, group in enumerate(log["orders"]):
            for j, wave in enumerate(group):
                for i in wave:
                    item = items[i]
                    verify(len(item["trace"]) == 12, "window count")
                    result = primary(s, *training[i, j], prompts[i][int(j >= 8)],
                                     (seed+i+j) % 2, forms, receipts)
                    match(item["trace"][j], result, f"{seed}.{mode}.{i}.{j}")
                    if j == 11:
                        grade(s, item, stage, process, final, prompts)
            if stage >= 3:
                s, receipts, export = restore(s, root, receipts, seed, 8*(stage+1), final,
                                              prompts, (frame, original))
                saved.append(export)
        bill = dict(paid=s.paid, monitor=8*len(s.ledger), accepted=len(s.codes), weights=s.w.size,
                    weights_bytes=s.w.nbytes, protected_bytes=s.c.nbytes, counts_bytes=s.counts.nbytes,
                    slots=sorted(s.stored), peak=training[0, 0][1].peak_bytes)
        match({k: run["bill"][k] for k in bill}, bill, f"{seed}.{mode}.bill")
        out.append(dict(mode=mode, windows=len(receipts), games=len(receipts)*32, **bill, saved=saved))
    print(seed, [r["paid"] for r in out], flush=True)
    return dict(seed=seed, log=sha256(raw).hexdigest(), root=root, base_paid=old_paid,
                layouts=log["layout_digest"], old_published=len(parent.codes), runs=out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        logs = list(pool.map(replay, SEEDS))
    totals = {}
    for mode in MODES:
        rows = [r for z in logs for r in z["runs"] if r["mode"] == mode]
        saved = [c for r in rows for c in r["saved"]]
        totals[mode] = dict(streams=len(rows), files=len(saved), bytes=sum(c["bytes"] for c in saved),
                            max_anchor_error=max(c["anchor_error"] for c in saved),
                            old_scores={f: sum(c["old_scores"][f] for c in saved) for f in old.FAMILIES},
                            old_differences=sum(c["old_differences"] for c in saved),
                            **{k: sum(r[k] for r in rows) for k in
                               ("windows", "games", "paid", "monitor", "accepted")})
    report = dict(plan=sha256(PLAN.read_bytes()).hexdigest(), totals=totals, logs=logs)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(totals)


if __name__ == "__main__":
    main()
