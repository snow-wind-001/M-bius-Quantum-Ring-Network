"""E12 active-path replay with two durable breaks and independent E11 score checks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from experiments import tide_online as online
from experiments.stride_arena import _prefix, draw
from mqr.studies import stride_language, tide_checkpoint as store
from mqr.studies.compose_student import sign
from mqr.studies.stride_fold import GuardedEncoder
from mqr.studies.stride_state import Encoder
from mqr.studies.tide_filter import MAPS, value
from mqr.studies.tide_student import Learner

OUT = online.ROOT/"analysis/results/tide_replay.json"
SEEDS = range(13301, 13333)


def verify(ok: bool, where: object) -> None:
    if not ok:
        raise ValueError(f"E12 mismatch at {where}")


def compare(expected: object, current: object, ctx: str) -> None:
    if isinstance(expected, dict):
        verify(isinstance(current, dict) and expected.keys() == current.keys(), ctx)
        for label, v in expected.items():
            compare(v, current[label], f"{ctx}.{label}")
    elif isinstance(expected, float):
        verify(abs(expected-current) <= 1e-10, ctx)
    else:
        verify(expected == current, ctx)


@lru_cache(maxsize=1)
def assets() -> tuple:
    event, forms = online.inputs()
    with np.load(online.lang.CACHE, allow_pickle=False) as z:
        native = {k: z[name].reshape(4, 120, 3) for k, name in
                  (("forced", "native_forced"), ("native", "native_top_sign"),
                   ("calibrated", "calibrated_top_sign"))}
    return event, forms, online.lang.questions(), stride_language.questions(), native


def old_panel(seed: int, parent, event: np.ndarray, questions: dict) -> tuple:
    """Fresh disjoint layouts for all 45 pair questions, including prior rejections."""
    base = 350000000+10000*(seed-13301)
    panels = [draw(base+8500+j, 24) for j in range(4)]
    fresh = {tuple(sorted(ep.moves[0, :20])) for ep in panels}
    verify(len(fresh) == 4, "duplicate new layout")
    for start, offsets in ((base, [*range(960), *range(2000, 6000), *range(7000, 7024)]),
                           ((seed-2000)*10000, [*range(540), *range(2000, 6000), *range(9200, 9204)])):
        verify(all(tuple(sorted(_prefix(start+j)[0])) not in fresh for j in offsets), "panel overlap")
    encoder = GuardedEncoder(parent.parent, event)
    proof = encoder.verify(*[[draw(base+7000+20*r+k, 12*r).moves for k in range(4)] for r in range(2)])
    histories = np.vstack([ep.moves for ep in panels])
    old = Encoder(parent.parent, event).encode(histories)
    frame = encoder.encode(histories)
    verify(proof["folded"] and np.array_equal(old.bits, frame.bits), "memory fold")
    original = []
    for pair, forms in questions.items():
        for form, q in zip(stride_language.FAMILIES, forms, strict=True):
            text = stride_language.bodies(form, *pair)
            original.append((form, pair, text, q, parent.answer(old, text, q).copy()))
    return frame, original, online.digest(histories.astype("<i8").tobytes())


def resume(s: Learner, root: str, receipts: list, seed: int, size: int, legacy: tuple,
           prompts: list) -> tuple:
    path = online.DATA/f"tide_{seed}_{size}.e12"
    payload = store.dump(s, root, receipts)
    if not path.exists():
        store.write(path, payload)
    verify(not path.is_symlink() and path.read_bytes() == payload, path.name)
    after, restored = store.load(path.read_bytes(), s.parent, root)
    verify(restored == receipts and len(after.ledger) == size and after.tracker.finished == size
           and after.current is None, "checkpoint frontier")
    frame, originals, _ = legacy
    counts = dict.fromkeys(stride_language.FAMILIES, 0)
    published = 0
    for form, pair, text, q, expected in originals:
        actual = after.answer(frame, text, q)
        verify(np.array_equal(actual, expected), (seed, size, form, pair))
        counts[form] += len(actual)
        if pair in after.parent.bindings:
            published += len(actual)
    err = online.check_all(after, prompts[:size])
    for key, _, forms in prompts[:size]:
        for _, q in forms:
            verify(after.read(key, q) == after.ledger[key]["code"], "restored E12 key")
    info = dict(file=path.name, sha256=online.digest(payload), bytes=len(payload), lessons=size,
                windows=len(restored), paid=after.paid, monitor=size*8, released=len(after.index),
                old_scores=counts, old_published_scores=published, differences=0, anchor_error=err)
    return after, restored, info


def run_one(s: Learner, t: int, samples: list, prompt: tuple, process: np.ndarray,
            final: tuple, perm: list, native: dict, receipts: list) -> dict:
    """Generate new commitments before consulting recorded actions or correctness."""
    triple, i, query = prompt
    pos, = np.flatnonzero((MAPS == perm).all(1))
    before = float(s.tracker.weights()[pos])
    details, spent = [], s.paid
    for j, (ep, bits, draw_rows, y, follow) in enumerate(samples):
        text, q = query[int(j >= 8)]
        scores, buy = s.offer(bits, text, q, draw_rows)
        a = sign(scores)
        board = ep.fork()
        board.play(a)
        branch, _ = board.reply()
        b = follow[np.arange(32), branch]
        board.finish(b)
        mask = np.zeros(32, dtype=bool)
        mask[buy] = True
        paid = board.feedback(y, mask)
        verify(board.paid == len(buy) and board.complete == 32 and
               paid == (a[buy] == y[buy]).tolist(), (t, j, "billing"))
        result = s.feedback(paid)
        receipts.append(store.receipt(text, q, bits, draw_rows, a, buy, paid))
        details.append(dict(**result, online=int(np.sum(y == a)), rows=buy.tolist(), verdict=paid,
                            actions=online.packed(a), second=online.packed(b)))
    d = s.ledger[triple]
    code = d["code"]
    verify(s.paid-spent == d["paid"] and all(s.read(triple, q) == code for _, q in query), "release")
    _, x, truth = final
    residual = value(x, code)
    scores = {mode: [float(np.mean(row[residual+1] == truth[t])) for row in bank[:, i]]
              for mode, bank in native.items()}
    actual = sign(query[0][1].bias+residual)
    check = float(np.mean(actual == truth[t]))
    verify(check == scores["forced"][0], "forced score")
    reached = next((w["n"] for w in details[:8] if process[t, w["code"]] >= .8), None)
    ok = bool(code and min(scores["forced"][:2]) >= .90)
    return dict(t=t, question=i, code=code, paid=d["paid"], cost=d["paid"] if ok else 24,
                registered=bool(code), qualified=ok, wrong=bool(code and not ok), scores=scores,
                score=check, native_ok=bool(code and min(scores["native"][:2]) >= .90),
                after2=float(process[t, details[0]["code"]]), n80=reached, capped=reached or 16,
                reached=reached is not None, online=sum(w["online"] for w in details)/384,
                prior=before, posterior=float(s.tracker.weights()[pos]), step=d["step"], drift=d["drift"],
                proposal=details[-1]["code"], reasons=d["reasons"], monitor=d["monitor"], train=d["train"],
                trace=details, endpoint=online.packed(actual))


def replay(seed: int) -> dict:
    raw = (online.DATA/f"tide_{seed}.json").read_bytes()
    log = json.loads(raw)
    event, forms, questions, old, native = assets()
    parent, root = online.previous(seed, event)
    ids, rules, permutations = online.course(seed)
    verify((seed, root, online.digest(online.PLAN.read_bytes()), ids, list(map(list, rules)),
            permutations, parent.paid) == tuple(log[k] for k in
            ("seed", "parent", "plan", "ids", "rules", "changes", "old_paid")), "source")
    lessons, process, final, proof, layouts = online.material(seed, parent, forms, event, rules)
    verify((proof, layouts) == (log["verified"], log["layouts"]), "material")
    prompts = []
    for i in ids[:64]:
        triple = online.TRIPLES[i]
        prompts.append((triple, i, [(online.lang.bodies(f, *triple), q)
                                     for f, q in zip(online.lang.FAMILIES, questions[triple], strict=True)]))
    legacy = old_panel(seed, parent, event, old)
    s = Learner(parent, "active")
    archived = log["streams"]["active"]
    verify(len(archived["rows"]) == 64, "course length")
    receipts, saved = [], []
    for t, prompt in enumerate(prompts):
        actual = run_one(s, t, lessons[t], prompt, process, final, permutations[t], native, receipts)
        compare(archived["rows"][t], actual, f"{seed}.{t}")
        if t+1 in (32, 64):
            s, receipts, item = resume(s, root, receipts, seed, t+1, legacy, prompts)
            saved.append(item)
    verify(s.paid == archived["paid"] == sum(len(w["correct"]) for w in receipts)
           and len(s.index) == archived["released"] and abs(s.check()-archived["max_drift"]) < 1e-10,
           "final ledger")
    print(seed, s.paid, len(s.index), flush=True)
    return dict(seed=seed, source=online.digest(raw), parent=root, layouts=layouts,
                fresh=legacy[-1], windows=len(receipts), games=len(receipts)*32, paid=s.paid,
                monitor=64*8, released=len(s.index), saved=saved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", choices=(1, 2, 3), type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        results = list(workers.map(replay, SEEDS))
    snapshots = [s for row in results for s in row["saved"]]
    totals = {key: sum(row[key] for row in results) for key in
              ("windows", "games", "paid", "monitor", "released")}
    totals.update(files=len(snapshots), bytes=sum(s["bytes"] for s in snapshots),
                  old_scores={f: sum(s["old_scores"][f] for s in snapshots) for f in stride_language.FAMILIES},
                  old_published_scores=sum(s["old_published_scores"] for s in snapshots),
                  differences=sum(s["differences"] for s in snapshots),
                  max_anchor_error=max(s["anchor_error"] for s in snapshots))
    record = dict(plan=online.digest(online.PLAN.read_bytes()), script=online.digest(Path(__file__).read_bytes()),
                  totals=totals, logs=results)
    OUT.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    print(totals)


if __name__ == "__main__":
    main()
