"""Independent E8 -> E9 behavior replay from released E8 books and stored E9 tables."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.factor_arena import targets
from experiments.factor_online import ROOT, inputs, questions, syllabus, version
from experiments.weave_arena import cells
from mqr.studies.bridge_board import labels
from mqr.studies.compose_student import sign
from mqr.studies.factor_checkpoint import load
from mqr.studies.relay_student import phase_states
from mqr.studies.weave_language import questions as new_questions
from mqr.studies.weave_student import MODES, Memory

RESULTS = ROOT/'analysis/results'
ARCHIVE = RESULTS/'weave_main.json.gz'
OUT = RESULTS/'weave_retention.json'
SEEDS = tuple(range(9101, 9133))
SUBSETS = ('base', 'T', 'P', 'TP', 'H', 'G', 'V', 'HGV')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mask_old(older: np.ndarray, newer: np.ndarray, cue: np.ndarray) -> np.ndarray:
    """Choose E8 only on strictly larger maximum cosine. Inputs are visible cue rows."""
    def unit(x):
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.isfinite(norm).all() or not (norm > 0).all():
            raise ValueError('Invalid query vector')
        return x/norm
    q = unit(cue)
    if not len(older):
        raise ValueError('Missing original skill dictionary')
    if not len(newer):
        return np.ones(len(cue), dtype=bool)
    return (q @ unit(older).T).max(1) > (q @ unit(newer).T).max(1)


def stats(y: np.ndarray, reference: np.ndarray, current: np.ndarray) -> dict:
    """[questions,128] per-query balanced accuracy and changed binary choices."""
    if (not len(y) or current.shape != reference.shape or reference.shape != y.shape or
            not np.isfinite(reference).all() or not np.isfinite(current).all()
            or not np.isin(y, (-1, 1)).all()):
        raise ValueError('Expected aligned signed labels and finite margins')
    plus = y > 0
    if not plus.any(1).all() or plus.all(1).any():
        raise ValueError('Need both answers for balanced accuracy')
    prior, now = sign(reference) == y, sign(current) == y
    changed = prior != now
    def accuracy(ok):
        return float(.5*(((ok & plus).sum(1)/plus.sum(1)) +
                         ((ok & ~plus).sum(1)/(~plus).sum(1))).mean())
    old, ba = accuracy(prior), accuracy(now)
    return dict(prompts=len(y), rows=int(y.size), flips=int(changed.sum()),
                any_changed=int(changed.any(1).sum()), lost=int((prior & ~now).sum()),
                gained=int((now & ~prior).sum()), max_abs_score_change=float(np.abs(reference-current).max()),
                rate=float(changed.mean()), old=old, ba=ba, loss=old-ba)


def old_stats(y: np.ndarray, original: np.ndarray, deployed: np.ndarray, kinds: np.ndarray) -> dict:
    result = {}
    for key in SUBSETS:
        subset = kinds == 'base' if key == 'base' else np.isin(kinds, list(key))
        result[key] = stats(y[subset], original[subset], deployed[subset])
    return result


def pack(scores: np.ndarray) -> list[str]:
    return [np.packbits(row >= 0).tobytes().hex() for row in scores]


def read_old(book, state: np.ndarray, moves: np.ndarray, forms: list, prompts: dict,
             source: int) -> tuple:
    """Published E8 combinations, including exact T/P wording and unbound H/G/V forms."""
    cases = [forms[0][r] for r in range(4)]
    truth = [labels(moves, r) for r in range(4)]
    kinds, items = ['base']*4, []
    for spec, receipt in zip(syllabus(source)[1], book.receipts, strict=True):
        if receipt['action'] not in ('add', 'bind'):
            continue
        target = targets(moves, spec)
        for j, (kind, q) in enumerate(zip('TPHGV', prompts[spec], strict=True)):
            cases.append(q)
            kinds.append(kind)
            items.append((list(spec), j))
            truth.append(target)
    exact = np.asarray([original_binding(book, q) for q in cases])
    np.testing.assert_array_equal(exact, np.isin(kinds, ['base', 'T', 'P']))
    raw = np.stack([book.score(state, q) for q in cases])
    return cases, np.stack(truth), np.array(kinds), raw, items


def original_binding(book, q) -> bool:
    """An original prompt is in either the foundational keys or published E8 keys."""
    return book.base.retrieve(q)[1] or book._binding(np.r_[1., q.cue]) is not None


def archived(scores: np.ndarray, items: list, novel: bool) -> list:
    return [[task, j, bits] for (task, j), bits in zip(items, pack(scores[4:]), strict=True)
            if (j >= 2) == novel]


def rebuild(book, run: dict, queries: list, seed: int) -> Memory:
    """Re-register only the paid published tables, never using any evaluation labels."""
    m = Memory(book, run['mode'], seed)
    for log, qs in zip(run['lessons'], queries, strict=True):
        decision = log['decision']
        if decision['action'] == 'add':
            op, step = m.register(tuple(qs[:2]), np.array(decision['table']))
            if op != 'add' or not np.isclose(step, decision['step'], rtol=1e-9, atol=1e-8):
                raise RuntimeError('Cannot reproduce table registration')
        elif decision['action'] != 'freeze':
            raise ValueError('Unknown operation')
        m.paid += decision['paid']
    if m.cost() != run['cost']:
        raise RuntimeError('Registration or scalar ledger differs')
    m.check()
    return m


def one(record: dict, event: np.ndarray, forms: list, prompts: dict, new: dict, tag: str) -> dict:
    seed, source = record['seed'], record['source']
    path = ROOT/'.external'/f'factor_student_{source}.bin'
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != record['root_hash'] or source != seed-1000:
        raise RuntimeError('Wrong initial book signature')
    book = load(blob, tag)
    if record['gate'] != 4 or book.base.search.selected != 4:
        raise RuntimeError('The four-move prefix is insufficient under another gate')
    moves = np.array(record['final_prefixes'])
    np.testing.assert_array_equal(cells(moves), record['final'])
    state = phase_states(event[np.arange(4) % 2, moves], (4,))[4]
    initial = Memory(book, seed=seed)
    np.testing.assert_array_equal(initial.indices(state), record['final_pred'])
    cases, truth, kinds, actual, items = read_old(book, state, moves, forms, prompts, source)
    before = np.stack([initial.score(state, q) for q in cases])
    novel = np.isin(kinds, list('HGV'))
    expected = np.array([q.bias for q in cases])[novel]
    np.testing.assert_array_equal(before[novel], np.broadcast_to(expected[:, None], before[novel].shape))
    logged = dict(base=pack(before[:4]), registered=archived(before, items, False),
                  novel=archived(before, items, True))
    if logged != record['before']:
        raise RuntimeError('Archived before scores do not match empty memory')
    empty = old_stats(truth, actual, before, kinds)
    old_keys = np.vstack((np.stack(book.base.keys), book.c[:, 1:]))
    new_cases = [new[i] for i in record['names']]
    hidden = [q[2] for q in new_cases]
    all_cues = np.stack([q.cue for q in cases+hidden])
    results = {}
    for run in record['results']:
        mode = run['mode']
        memory = rebuild(book, run, new_cases, seed)
        deployed = np.stack([memory.score(state, q) for q in cases])
        if (archived(deployed, items, True) != run['old_rewrites']
                or run['protected'] != int((~novel).sum())):
            raise RuntimeError('Reconstructed old rewrite mismatch')
        results[mode] = old_stats(truth, actual, deployed, kinds)
        if mode != 'active':
            continue
        # Strict nearest-gallery choice is fixed before scoring either family's labels.
        gate = mask_old(old_keys, memory.c[:, 1:], all_cues)
        fallback = np.where(gate[:len(cases), None], actual, deployed)
        extra = old_stats(truth, actual, fallback, kinds)
        nearer = {k: int(gate[:len(cases)][kinds == k].sum()) for k in ('H', 'G', 'V')}
        fresh = np.stack([memory.score(state, q) for q in hidden])
        if pack(fresh) != [lesson['end'][2] for lesson in run['lessons']]:
            raise RuntimeError('Reconstructed E9 H actions differ')
        alt = np.stack([book.score(state, q) for q in hidden])
        routed = np.where(gate[len(cases):, None], alt, fresh)
        y = np.asarray(record['tables'])[:, cells(moves)]
        additions = dict(old=extra, old_to_old=nearer,
                         new_H=stats(y, fresh, routed), new_to_old=int(gate[len(cases):].sum()),
                         active_keys=int(len(memory.c)))
    if set(results) != set(MODES):
        raise RuntimeError('Missing study arm')
    return dict(seed=seed, source=source, book_sha256=record['root_hash'], old_keys=len(old_keys),
                paired_tasks=int(novel.sum()//3), empty=empty, results=results, fallback=additions)


def aggregate(rows: list[dict], idx: np.ndarray) -> dict:
    counts = {k: sum(r[k] for r in rows) for k in ('prompts','rows','flips','any_changed','lost','gained')}
    for k in ('old','ba','loss','rate'):
        values = np.array([r[k] for r in rows])
        counts[k] = [float(values.mean()), *np.quantile(values[idx].mean(1), [.025, .975]).tolist()]
    counts['max_abs_score_change'] = max(r['max_abs_score_change'] for r in rows)
    return counts


def main() -> None:
    with gzip.open(ARCHIVE, 'rt') as stream:
        records = json.load(stream)
    if sorted(r['seed'] for r in records) != list(SEEDS):
        raise RuntimeError('Unexpected seed schedule')
    event, forms = inputs()
    prompts, new, tag = questions(), new_questions(), version()
    rows = []
    for rec in sorted(records, key=lambda v: v['seed']):
        rows.append(one(rec, event, forms, prompts, new, tag))
        if rec['seed'] % 8 == 0:
            print('Replayed', rec['seed'], flush=True)
    idx = np.random.default_rng(9181).integers(32, size=(10000, 32))
    measures = {name: [x['results'][name] for x in rows] for name in MODES}
    measures.update(empty=[x['empty'] for x in rows], fallback=[x['fallback']['old'] for x in rows])
    summary = {name: {key: aggregate([v[key] for v in runs], idx) for key in SUBSETS}
               for name, runs in measures.items()}
    extra = dict(new_H=aggregate([r['fallback']['new_H'] for r in rows], idx),
                 old_to_old={k: sum(r['fallback']['old_to_old'][k] for r in rows) for k in 'HGV'},
                 new_to_old=sum(r['fallback']['new_to_old'] for r in rows))
    files = (Path(__file__).resolve(), ARCHIVE, ROOT/'.external/weave_questions.npz',
             ROOT/'mqr/studies/weave_student.py', ROOT/'experiments/factor_online.py',
             ROOT/'mqr/studies/factor_student.py', ROOT/'mqr/studies/factor_checkpoint.py',
             ROOT/'mqr/studies/relay_student.py')
    report = dict(seeds=SEEDS, feature_version=tag, sources={str(p.relative_to(ROOT)):digest(p) for p in files},
                  rows=rows, summary=summary, fallback=extra)
    OUT.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    for name, metrics in summary.items():
        print(name, metrics['HGV'])
    print(extra)


if __name__ == '__main__':
    main()
