"""Run the paired E8 courses. Only states, visible queries and paid rewards enter lessons."""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from time import perf_counter

import numpy as np

from experiments.compose_online import ROOT, inputs, play, TEST_LAGS, FORMS
from experiments.factor_arena import cells, targets, Turn
from mqr.studies.bridge_board import labels
from mqr.studies.compose_portable import Portable
from mqr.studies.compose_student import sign
from mqr.studies.factor_language import FAMILIES, OPS
from mqr.studies.factor_student import Book, Lesson, MODES
from mqr.studies.relay_student import Query, phase_states
from mqr.studies.relay_arena import Arena, panel

CACHE = ROOT/'.external/factor_questions.npz'
TASKS = [(i, j, op) for i, j in combinations(range(4), 2) for op in OPS]
ARMS = (*MODES, 'reset')


def version() -> str:
    sources = (CACHE, ROOT/'.external/compose_language.npz', ROOT/'.external/bridge_qwen.npz')
    return hashlib.sha256(b''.join(f.read_bytes() for f in sources)).hexdigest()


def questions() -> dict:
    from mqr.studies.factor_language import bodies
    with np.load(CACHE, allow_pickle=False) as d:
        cues, biases, scales, texts = (d[k] for k in ('cue', 'bias', 'scale', 'text'))
    result = {spec:[] for spec in TASKS}
    for f, form in enumerate(FAMILIES):
        for k, spec in enumerate(TASKS, 24*f):
            if bodies(form, *spec) not in texts[k]:
                raise ValueError('Different question corpus')
            result[spec].append(Query(cues[k], float(biases[k]), float(scales[k])))
    return result


def syllabus(seed: int) -> tuple:
    rng = np.random.default_rng([seed, 801])
    prefix = rng.permutation(4).tolist()
    by_operation = [rng.permutation(np.arange(k, 24, 4)).tolist() for k in range(4)]
    sealed = [TASKS[r.pop()] for r in by_operation]
    order = [TASKS[by_operation[k][t]] for t in range(5) for k in rng.permutation(4)]
    return prefix, order, sealed


def course(seed: int, event: np.ndarray, forms: list) -> tuple:
    arena = Arena(seed, event)
    process, final = (panel(arena, TEST_LAGS) for _ in range(2))
    prefix, order, sealed = syllabus(seed)
    base = Portable(seed=seed, policy='full')
    foundation = []
    for rule in prefix:
        base.begin()
        trace = []
        for j in range(8):
            ep = arena.draw((2, 6, 10, 6)[j % 4])
            t = play(base, event, ep, rule, None, forms[FORMS[j % 4]][rule], forms)
            trace.append(dict(a=t['primary'], y=t['bought']))
        foundation.append(dict(rule=rule, trace=trace, decision=base.publish()))
    if base.paid != 512 or base.follow_paid or base.check() < -1e-8:
        raise ArithmeticError('Prefix check')
    steps = [[arena.draw(d) for d in (2, 6, 10, 6)] for _ in order]
    return base, foundation, steps, order, sealed, process, final


def score(moves: np.ndarray, spec: tuple, result: np.ndarray) -> dict:
    """Keep counts from all four true cells plus balance, including any failures."""
    u, y = cells(moves, spec), targets(moves, spec)
    ok = result == y
    counts = np.bincount(u, minlength=4)
    if not np.all(counts == len(y)//4):
        raise ArithmeticError('Incomplete evaluation panel')
    hits = np.bincount(u[ok], minlength=4)
    b = float(.5*(ok[y == 1].mean()+ok[y == -1].mean()))
    # Save all actions on the panel for exact later regrading.
    return dict(cells=hits.tolist(), ba=b, pass90=bool(b >= .90 and np.all(hits >= counts*.80)),
                actions=np.packbits(result > 0).tobytes().hex())


def exam(book: Book, panel_: tuple, q: Query, spec: tuple, trial: Lesson | None = None) -> dict:
    state = panel_[1][book.base.search.selected]
    obs = trial if trial is not None else book
    return score(panel_[0], spec, sign(obs.score(state, q)))


def old_exam(book: Book, panel_: tuple, forms: list) -> list:
    state = panel_[1][book.base.search.selected]
    return [float(np.mean(sign(book.score(state, forms[0][r])) == labels(panel_[0], r)))
            for r in range(4)]


def interact(lesson: Lesson, ep, q: Query, spec: tuple, event: np.ndarray, forms: list,
             axis: int) -> dict:
    """Commit all primary and follow decisions before settling any paid sign."""
    book = lesson.book
    k = book.base.search.selected
    turn = Turn(ep)
    margins, mask = lesson.action(ep.states[k], q)
    a = sign(margins)
    turn.play(a)
    branch, added = turn.reply()
    related = axis*2+branch
    moves = np.column_stack((ep.moves, added))
    state = phase_states(event[np.arange(moves.shape[1]) % 2, moves], (k,))[k]
    b = np.empty(16, dtype=int)
    for r in np.unique(related):
        get = related == r
        b[get] = sign(book.score(state[get], forms[0][r]))
    turn.finish(b)
    y = turn.feedback(spec, mask)
    row = lesson.feedback((a[mask] == y[mask]).tolist())
    if (turn.complete != 16 or row['n'] != turn.paid or not np.array_equal(y, row['labels'])):
        raise RuntimeError('Payment or finish mismatch')
    row.update(a=a.tolist(), b=b.tolist(), axis=axis, branch=branch.tolist(), done=turn.complete)
    return row


def grade(logs: list, batches: list) -> None:
    for lesson, eps in zip(logs, batches):
        for t, ep in zip(lesson['trace'], eps):
            y = targets(ep.moves, lesson['task'])
            ok = y == t['a']
            other = labels(ep.moves[:, :4], 2*t['axis']+np.array(t['branch']))
            ok2 = other == t['b']
            t.update(first=int(ok.sum()), second=int(ok2.sum()), both=int(np.sum(ok & ok2)))


def run(seed: int, mode: str, data: tuple, event: np.ndarray, forms: list,
        cues: dict, *, dev: bool, export: bool = False, factory: type[Book] = Book) -> dict:
    base, _, batches, order, sealed, process, final = data
    reset = mode == 'reset'
    book = factory(base, 'factor' if reset else mode)
    logs, old = [], [old_exam(book, process, forms)]
    seconds = 0.
    for l, (spec, episodes) in enumerate(zip(order, batches)):
        if reset:
            book = Book(base)
        q, p = cues[spec][:2]
        trial = Lesson(book, 100*seed+l)
        curve = [exam(book, process, q, spec)]
        trace = []
        for j, ep in enumerate(episodes):
            start = perf_counter()
            item = interact(trial, ep, q if j < 3 else p, spec, event, forms, (seed+j+l) % 2)
            seconds += perf_counter()-start
            trace.append(item)
            curve.append(exam(book, process, q, spec, trial))
        release = [exam(book, process, name, spec) for name in (q, p)]
        old.append(old_exam(book, process, forms))
        entry = dict(task=spec, trace=trace, curve=curve, release=release, decision=trial.result)
        if reset:
            entry['end'] = [exam(book, final, name, spec) for name in cues[spec][:2 if dev else None]]
        else:
            # Deployed standard scores on every learned task after each lesson.
            for prev in logs:
                earlier = prev['task']
                prev['track'].append(exam(book, process, cues[earlier][0], earlier))
            entry['track'] = [release[0]]
        logs.append(entry)
    if not reset:
        for entry in logs:
            spec = entry['task']
            entry['end'] = [exam(book, final, name, spec) for name in cues[spec][:2 if dev else None]]
        if sum(z['decision']['n'] for z in logs) != book.paid:
            raise RuntimeError('Incorrect funding')
    grade(logs, batches)
    hidden = [] if reset or dev else [
        dict(task=task, end=[exam(book, final, name, task) for name in cues[task]])
        for task in sealed]
    if export:
        if reset or factory is not Book:
            raise ValueError('Only a single deployable student can be exported')
        from mqr.studies.factor_checkpoint import dump, load
        tag = version()
        serialized = dump(book, tag)
        restored = load(serialized, tag)
        if not all([exam(restored, final, name, x['task']) for name in cues[x['task']][:len(x['end'])]]
                   == x['end'] for x in logs+hidden):
            raise ArithmeticError('Restored answers changed')
        (ROOT/'.external'/f'factor_student_{seed}.bin').write_bytes(serialized)
    return dict(mode=mode, seconds=seconds, cost=book.cost() if not reset else None,
                old=old, old_end=old_exam(book, final, forms), lessons=logs, sealed=hidden)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--dev', action='store_true')
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    s = args.seed
    event, forms = inputs()
    cues = questions()
    data = course(s, event, forms)
    obj = dict(seed=s, version=version(), prefix=data[1], gate=data[0].search.selected,
               base_cost=data[0].cost(), actions=[], results=[])
    obj['actions'] = [p[0].tolist() for p in data[-2:]]
    obj['prefixes'] = [[ep.moves[:, :4].tolist() for ep in batch] for batch in data[2]]
    for mode in ARMS:
        rec = run(s, mode, data, event, forms, cues, dev=args.dev,
                  export=args.export and mode == 'factor')
        obj['results'].append(rec)
        rows = rec['lessons']
        print(s, mode, sum(t['decision']['n'] for t in rows),
              sum(t['curve'][0]['pass90'] for t in rows),
              sum(t['trace'][0]['ties'] == 1 for t in rows),
              sum(t['release'][0]['pass90'] for t in rows), round(rec['seconds'], 3), flush=True)
    tag = 'dev' if args.dev else 'main'
    path = ROOT/'.external'/f'factor_{tag}_{s}.json'
    path.write_text(json.dumps(obj, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
