"""E11. Follow identical unseen tests across paid, interruptible streams of compound rules."""
from __future__ import annotations

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np

from experiments.orbit_online import DATA, ROOT, inputs, load, version
from experiments.stride_arena import draw
from mqr.studies import orbit_checkpoint, stride_language as language
from mqr.studies.compose_student import sign
from mqr.studies.orbit_state import Encoder as OldEncoder
from mqr.studies.stride_state import Encoder
from mqr.studies.stride_student import ARMS, Student, key, products, value

PLAN = ROOT/'analysis/stride_plan.md'
PAIRS = language.PAIRS
PROBES = ('factor', 'ablated', 'qwen')


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def predecessor(source: int, event: np.ndarray) -> tuple:
    old = (DATA/f'weave_banks_{source}.e9').read_bytes()
    root = load(old, version())
    blob = (DATA/f'orbit_{source}.e10').read_bytes()
    orbit = orbit_checkpoint.restore(blob, root, digest(old), OldEncoder(root.book, event))
    return orbit, digest(blob)


def curriculum(seed: int) -> tuple:
    """Evaluator only. No hidden pairing, initial polarity or task number in an offer."""
    rng = np.random.default_rng([seed, 11101])
    mapping = rng.permutation(10)
    rules = []
    for a, b in PAIRS:
        u, v = int(mapping[a]), int(mapping[b])
        rules.append((u, v, int(rng.choice([-1, 1])) if u//2 != v//2 else 0))
    clean = rng.permutation([i for i, r in enumerate(rules) if r[2]]).tolist()
    null = rng.permutation([i for i, r in enumerate(rules) if not r[2]]).tolist()
    groups = [clean[8*k:8*k+8] for k in range(5)]
    for i, j in enumerate(null):
        groups[i % 4].append(j)
    orders = [[rng.permutation(g).tolist() for _ in range(12)] for g in groups]
    return mapping.tolist(), rules, groups, orders


def labels(truth: np.ndarray, rule: tuple, salt: int) -> np.ndarray:
    a, b, s = rule
    if not s:
        rng = np.random.default_rng(salt)
        return np.concatenate([rng.permutation(np.repeat([-1, 1], 16)) for _ in range(len(truth)//32)])
    return s*truth[:, a//2, a % 2]*truth[:, b//2, b % 2]


def panel(seed: int, block: int, encoder: Encoder) -> tuple:
    # All 32 directions for the endpoint. Complementary fraction of 16 for process grading.
    by_direction = {}
    for i in range(2000):
        ep = draw(seed*10000+block*2000+i, 12+2*(i % 7))
        idx = int((ep.truth[0, :, 0] == ep.truth[0, :, 1]).astype(int) @ (1 << np.arange(5)))
        if block == 1 and idx.bit_count() % 2:
            continue
        by_direction.setdefault(idx, ep)
        if len(by_direction) == (16 if block == 1 else 32):
            break
    if len(by_direction) != (16 if block == 1 else 32):
        raise RuntimeError('Missing direction')
    rows = list(by_direction.values())
    bits = np.concatenate([encoder.encode(ep.moves).bits for ep in rows])
    return products(bits), np.concatenate([ep.truth for ep in rows]), [ep.moves[0, :20].tolist() for ep in rows]


def panel_scores(table: tuple, rules: list, seed: int) -> tuple[np.ndarray, np.ndarray]:
    x, true, _ = table
    y = np.stack([labels(true, rule, seed*10000+8800+i) for i, rule in enumerate(rules)])
    # Promote int8 before summation over 1024 rows. Column 0 is the frozen, constant prediction.
    avg = y.astype(float) @ x.astype(float) / len(x)
    return np.column_stack([np.full(len(rules), .5), .5+.5*avg, .5-.5*avg[:, ::-1]]), y


def examples(seed: int, encoder: Encoder, handles: list, rules: list, forms: list) -> tuple:
    rows, saved = {}, []
    start = perf_counter()
    for i, rule in enumerate(rules):
        for j in range(12):
            ep = draw(seed*10000+i*12+j, j % 6*2)
            frame = encoder.encode(ep.moves)
            # Second question is fixed by the observed reply. A's write gate is already closed.
            axis = (seed+i+j) % 2
            follow = np.stack([sign(encoder.old.book.score(frame.base, forms[0][2*axis+k]))
                               for k in (0, 1)], axis=1)
            lottery = np.sort(np.random.default_rng([seed, 119, i, j]).choice(32, 2, replace=False))
            truth = labels(ep.truth, rule, seed*10000+7000+i*12+j)
            rows[i, j] = (ep, frame.bits, handles[i][int(j >= 8)], lottery, truth, follow)
            saved.append(ep.moves[0, :20].tolist())
    return rows, saved, perf_counter()-start


def perform(student: Student, sample: tuple, audited: bool) -> dict:
    ep, bits, (body, q), lottery, target, follow = sample
    a, req = student.offer(bits, body, q, lottery)
    game = ep.fork()
    game.play(a)
    branch, _ = game.reply()
    second = follow[np.arange(32), branch]
    game.finish(second)
    mask = np.isin(np.arange(32), req)
    verdict = game.feedback(target, mask)
    info = student.feedback(verdict)
    if game.complete != 32 or len(req) != game.paid or verdict != (a[req] == target[req]).tolist():
        raise ArithmeticError('Illegal action settlement')
    if audited:
        info.update(rows=req.tolist(), answers=a[req].tolist(), correct=verdict,
                    actions=np.packbits(a > 0).tobytes().hex(),
                    second=np.packbits(second > 0).tobytes().hex(), online=int((a == target).sum()))
    return info


def grade(student: Student, i: int, seq: list, process: np.ndarray, terminal: np.ndarray,
          handles: list) -> dict:
    decision = seq[-1]['decision']
    code = student.read(PAIRS[i], handles[i][0][1])
    if decision['code'] != code:
        raise ArithmeticError('Reader and decision disagree')
    first = seq[0]['code']
    curve = [(r['n'], float(process[i, r['code']])) for r in seq[:8]]
    n80 = next((n for n, acc in curve if acc >= .80), None)
    n = decision['paid']
    acc = float(terminal[i, code])
    passed = bool(code and acc >= .9)
    return dict(pair=i, paid=n, cost=n if passed else 24, qualified=passed, score=acc, code=code,
                published=bool(code), after2=float(process[i, first]), n80=n80, capped=n80 or 16,
                reached=n80 is not None, action=decision['action'])


def probes(teacher: Student, mode: str, ids: list, samples: dict, process: np.ndarray,
           terminal: np.ndarray, handles: list) -> list:
    # Never teach the next test using an earlier probe. Each clone dies at the end of one question.
    out = []
    for i in ids:
        branch = teacher.fork()
        if mode == 'ablated':
            branch.mode = 'reset'
        seq = [perform(branch, samples[i, j], False) for j in range(12)]
        item = grade(branch, i, seq, process, terminal, handles)
        item['path'] = [[r['n'], r['code']] for r in seq[:8]]
        item['decision'] = seq[-1]['decision']
        if branch.paid != teacher.paid+item['paid']:
            raise ArithmeticError('Branch budget changed')
        out.append(item)
    return out


def run(mode: str, parent, samples: dict, handles: list, groups: list, orders: list,
        process: np.ndarray, terminal: np.ndarray, held: tuple, y: np.ndarray) -> dict:
    student = Student(parent, mode)
    out, snapshots = [], {}
    trace = [[] for _ in PAIRS]
    ready = {}
    elapsed = exam_seconds = shadow = 0.
    for step in range(5):
        for probe in (('factor', 'ablated') if mode == 'factor' else ('qwen',) if mode == 'qwen' else ()):
            begin = perf_counter()
            snapshots.setdefault(probe, []).append(probes(student, probe, groups[4], samples,
                                                           process, terminal, handles))
            shadow += perf_counter()-begin
        begin = perf_counter()
        for j, wave in enumerate(orders[step]):
            for i in wave:
                seq = trace[i]
                info = perform(student, samples[i, j], True)
                seq.append(info)
                if j == 11:
                    item = grade(student, i, seq, process, terminal, handles)
                    item.update(stage=step, trace=seq)
                    out.append(item)
                    ready[i] = item['code']
        elapsed += perf_counter()-begin
        # Reopen every earlier exercise through the actual protected query and wording path.
        begin = perf_counter()
        for i, code in ready.items():
            for body, q in handles[i]:
                now = student.read(key(body), q)
                if now != code:
                    raise ArithmeticError('Former query changed its meaning')
                if not np.array_equal(value(held[0], now), value(held[0], code)):
                    raise ArithmeticError('Old action changed')
        exam_seconds += perf_counter()-begin
    for item in out:
        i, c = item['pair'], item['code']
        v = value(held[0], c)
        # In this bank nonzero answers override the sign of the frozen bias. Score all forms.
        scores = [float(np.mean(sign(v+q.bias) == y[i])) for _, q in handles[i]]
        if not all(t == item['score'] for t in scores):
            raise ArithmeticError('Grading shortcut disagrees with actions')
        item['positive'] = np.packbits(v > 0).tobytes().hex()
    if student.attempts or student.pending or sum(t['paid'] for t in out) != student.paid:
        raise ArithmeticError('Unsettled stream')
    bill = dict(paid=student.paid, monitor=len(out)*8, accepted=len(student.codes),
                weights=student.w.size, weights_bytes=student.w.nbytes, protected_bytes=student.c.nbytes,
                counts_bytes=student.counts.nbytes, slots=sorted(student.stored), peak=1541,
                interaction_seconds=elapsed, exam_seconds=exam_seconds, probe_seconds=shadow,
                probe_labels=sum(r['paid'] for stages in snapshots.values() for rows in stages for r in rows))
    return dict(mode=mode, lessons=out, probes=snapshots, bill=bill), student


def study(seed: int) -> dict:
    t = perf_counter()
    source = 9301 if seed == 11201 else seed-2000
    event, forms = inputs()
    parent, boundary = predecessor(source, event)
    encoder = Encoder(parent, event)
    mapping, rules, groups, orders = curriculum(seed)
    queries = language.questions()
    handles = [[(language.bodies(f, *pair), q) for f, q in zip(language.FAMILIES, queries[pair])]
               for pair in PAIRS]
    samples, seen, prep = examples(seed, encoder, handles, rules, forms)
    audit = panel(seed, 1, encoder)
    exam = panel(seed, 2, encoder)
    layouts = [tuple(sorted(row)) for row in seen+audit[2]+exam[2]]
    if len(set(layouts)) != len(layouts):
        raise ValueError('Matched initial layout across splits')
    process, _ = panel_scores(audit, rules, seed)
    terminal, y = panel_scores(exam, rules, seed)
    base = parent.source.book.base
    bill = (base.paid+base.follow_paid+parent.source.book.paid+parent.source.paid+
            sum(item['paid'] for item in parent.ledger))
    obj = dict(seed=seed, source=source, root=boundary, plan=digest(PLAN.read_bytes()), mapping=mapping,
               rules=rules, groups=groups, orders=orders, base_paid=bill, prep_seconds=prep,
               layout_digest=digest(np.array(layouts, dtype='<i8').tobytes()),
               truth=[np.packbits(row > 0).tobytes().hex() for row in y], runs=[])
    for mode in ARMS:
        result, student = run(mode, parent, samples, handles, groups, orders, process, terminal, exam, y)
        obj['runs'].append(result)
        print(seed, mode, student.paid, len(student.codes), round(perf_counter()-t, 1), flush=True)
    (DATA/f'stride_{seed}.json').write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False))
    return obj


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True, choices=[11201, *range(11301, 11333)])
    study(p.parse_args().seed)
