"""Continue a real E8 student on 32 new paid tasks with action-dependent Go replies."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.factor_online import ROOT, TEST_LAGS, inputs, questions as old_cues, syllabus as old_plan, version
from experiments.weave_arena import Arena, Turn, cells, panel, shift, syllabus
from mqr.studies.compose_student import sign
from mqr.studies.factor_checkpoint import load
from mqr.studies.relay_student import phase_states
from mqr.studies.weave_language import questions
from mqr.studies.weave_student import Memory, Lesson, MODES, discretize

DATA = ROOT/'.external'


def initial(seed: int) -> int:
    return 8101+(seed-1) % 100


def outcomes(signs: np.ndarray) -> str:
    return np.packbits(signs > 0).tobytes().hex()


def course(seed: int, source: int, event: np.ndarray) -> tuple:
    p, y, names = syllabus(seed)
    switched, extra = shift(seed, y)
    names += np.random.default_rng([seed, 941]).permutation(
        sorted(set(range(32))-set(names))).tolist()
    table = np.vstack((y, extra))
    # Advance the same layout generator beyond the prefix for this exact E8 student.
    arena = Arena(seed, event)
    if seed >= 9101:
        old = json.loads((DATA/f'factor_main_{source}.json').read_text())
        previous = Arena(source, event)
        for _ in range(16+32):
            previous.source.draw()
        for batch in old['prefixes']:
            for rows in batch:
                if not np.array_equal(previous.source.draw(), rows):
                    raise ValueError('E8 layout offset')
        arena.source = previous.source
    process, final = (panel(arena, TEST_LAGS) for _ in range(2))
    tasks = [[arena.draw(d) for d in (2,6,10,6,2,10)] for _ in names]
    return p, switched, table, names, process, final, tasks


def perform(trial: Lesson, ep, q, table: np.ndarray, axis: int,
            event: np.ndarray, forms: list) -> dict:
    """Recompute old skill behavior after the actual first decision and white reply."""
    student = trial.student
    gate = student.book.base.search.selected
    ids = student.indices(ep.states[gate])
    scores, mask = trial.action(ids, q)
    turn = Turn(ep)
    a = sign(scores)
    turn.play(a)
    branch, added = turn.reply()
    related = axis*2+branch
    seq = np.column_stack((ep.moves, added))
    hidden = phase_states(event[np.arange(seq.shape[1]) % 2, seq], (gate,))[gate]
    b = np.empty(16, dtype=int)
    for r in np.unique(related):
        take = related == r
        b[take] = sign(student.score(hidden[take], forms[0][r]))
    turn.finish(b)
    y = turn.feedback(table, mask)
    item = trial.feedback((a[mask] == y[mask]).tolist())
    if (turn.complete != 16 or turn.paid != item['n'] or not np.array_equal(y, item['y'])
            or not np.array_equal(a, item['a'])):
        raise RuntimeError('Action settlement failed')
    item.update(b=b.tolist(), branch=branch.tolist(), axis=axis, done=turn.complete,
                output=discretize(trial.value).tolist())
    return item


def old_test(student: Memory, panel_: tuple, forms: list, source: int) -> dict:
    """Track previously deployed prompts and unregistered rewrites independently."""
    hidden = panel_[1][student.book.base.search.selected]
    initial_answers = []
    for k, q in enumerate(forms[0]):
        if k >= 4:
            break
        initial_answers.append(outcomes(student.score(hidden, q)))
    result = {'base':initial_answers, 'registered':[], 'novel':[]}
    cues = old_cues()
    for spec, record in zip(old_plan(source)[1], student.book.receipts, strict=True):
        if record['action'] not in ('add','bind'):
            continue
        for i, q in enumerate(cues[spec]):
            result['registered' if i < 2 else 'novel'].append(
                [list(spec), i, outcomes(student.score(hidden, q))])
    return result


def run(student: Memory, data: tuple, event: np.ndarray, forms: list,
        cues: list, before: dict, lesson_cls: type[Lesson] = Lesson,
        source: int | None = None) -> tuple:
    _, _, tables, names, process, final, episodes = data
    gate = student.book.base.search.selected
    pi = student.indices(process[1][gate])
    fi = student.indices(final[1][gate])
    logs = []
    seconds = 0.
    for k, (windows, questions_, truth) in enumerate(zip(episodes, cues, tables, strict=True)):
        t, p = questions_[:2]
        start = perf_counter()
        lesson = lesson_cls(student)
        seconds += perf_counter()-start
        curve = [outcomes(sign(lesson.score(pi, t)))]
        trace = []
        for j, ep in enumerate(windows):
            start = perf_counter()
            item = perform(lesson, ep, p if j == 5 else t, truth, (k+j+student.seed) % 2, event, forms)
            seconds += perf_counter()-start
            trace.append(item)
            if j < 5:
                curve.append(outcomes(sign(lesson.score(pi, t))))
        result = lesson.result
        fit = sign(discretize(lesson.value)+t.bias)
        release = outcomes(sign(student.score(process[1][gate], t)))
        if result['action'] == 'add' and release != curve[-1]:
            raise ArithmeticError('Changed on publication')
        for h, row in enumerate(logs):
            if row['decision']['action'] == 'add':
                answer = outcomes(sign(student.lookup(cues[h][0])[pi]+cues[h][0].bias))
                if row['release'] != answer:
                    raise ArithmeticError('Old published decision drifted')
        logs.append(dict(curve=curve, trace=trace, decision=result, fit=fit.tolist(), release=release,
                         strong=int((lesson.edges >= .8).sum()//2)))
    scores = []
    for row, queries in zip(logs, cues, strict=True):
        group = np.stack([student.score(final[1][gate], q) for q in queries])
        scores.append(group)
        row['end'] = [outcomes(sign(v)) for v in group]
    end = old_test(student, final, forms, initial(student.seed) if source is None else source)
    if before['registered'] != end['registered'] or before['base'] != end['base']:
        raise ArithmeticError('An original E8 question changed')
    if sum(z['decision']['paid'] for z in logs) != student.paid:
        raise ArithmeticError('Ledger mismatch')
    return dict(mode=student.mode, lessons=logs, cost=student.cost(), seconds=seconds,
                old_rewrites=end['novel'], protected=len(end['registered'])+len(end['base'])), np.stack(scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    s = parser.parse_args().seed
    if not (9001 <= s <= 9004 or 9101 <= s <= 9132):
        raise ValueError('Use a declared seed')
    source = initial(s)
    event, forms = inputs()
    raw = (DATA/f'factor_student_{source}.bin').read_bytes()
    book = load(raw, version())
    st = Memory(book, seed=s)
    data = course(s, source, event)
    p, sw, tables, names, process, final, steps = data
    lookup = questions()
    cues = [lookup[i] for i in names]
    before = old_test(st, final, forms, source)
    gate = book.base.search.selected
    obj = dict(seed=s, source=source, gate=gate, root_hash=hashlib.sha256(raw).hexdigest(),
               base_paid=book.base.paid+book.base.follow_paid+book.paid,
               names=names, pairs=p.tolist(), shifted=sw.tolist(), tables=tables.tolist(),
               process=cells(process[0]).tolist(), final=cells(final[0]).tolist(),
               process_prefixes=process[0].tolist(), final_prefixes=final[0].tolist(),
               process_pred=st.indices(process[1][gate]).tolist(), final_pred=st.indices(final[1][gate]).tolist(),
               original=[outcomes(sign(book.score(final[1][gate], t[0]))) for t in cues],
               bias=[[q.bias for q in group] for group in cues], before=before,
               prefixes=[[ep.moves[:, :4].tolist() for ep in batch] for batch in steps], results=[])
    for mode in MODES:
        student = Memory(book, mode, s)
        runlog, scores = run(student, data, event, forms, cues, before)
        obj['results'].append(runlog)
        if mode == 'active':
            file = DATA/f'weave_scores_{s}.npz'
            reg = np.array([x['decision']['action'] == 'add' for x in runlog['lessons']])
            np.savez(file, seed=s, nick=names, registered=reg, scores=scores, actions=sign(scores),
                     truth=tables[:, cells(final[0])])
            obj['score_hash'] = hashlib.sha256(file.read_bytes()).hexdigest()
        print(s, mode, student.paid, len(student.c)//2, round(runlog['seconds'], 2), flush=True)
    dest = DATA/f"weave_{'dev' if s < 9101 else 'main'}_{s}.json"
    dest.write_text(json.dumps(obj, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
