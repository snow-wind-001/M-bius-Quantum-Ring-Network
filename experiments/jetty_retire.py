"""E15. One consolidation attempt per E14 archive, followed by a fresh service stream."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
import json
from time import perf_counter

import numpy as np

from experiments.buoy_cycle import EXAMS, schedule, text
from experiments.buoy_online import DATA, ROOT, SEEDS, inputs, restore, course, TRIPLES, truth, draw, digest
from experiments.orbit_arena import _POINTS
from experiments.stride_arena import _prefix, _safe
from mqr.studies.buoy_archive import Session, load
from mqr.studies.compose_student import sign
from mqr.studies.harbor_rule import rotation
from mqr.studies.jetty_retire import Actions, NOW, PAST, Projection, certify, distil, gate, linear, project
from mqr.studies.stride_fold import FoldStream
from mqr.studies.stride_state import Encoder

PLAN = ROOT/'analysis/jetty_retire_plan.md'


def prompts(seed: int, bank: list, service: Session) -> list:
    """Eight new noun sets outside both E14 teaching and E14 service checks."""
    used = {tuple(sorted(set(pair[0]+pair[1]))) for pair, _, _ in schedule(seed)[1]}
    groups = [[k for k in combinations(s, 3) if k in bank]
              for s in combinations(range(10), 4) if s not in used]
    rng = np.random.default_rng([seed, 20995])
    result = []
    for n in rng.permutation([i for i, g in enumerate(groups) if len(g) >= 2])[:8]:
        pair = tuple(groups[n][j] for j in rng.choice(len(groups[n]), 2, replace=False))
        items = []
        for name in EXAMS:
            for cell in range(4):
                sentence, answer = text(pair, name, cell)
                item, ids, off = service.describe(sentence, None)
                if not off:
                    raise ValueError('Missing archived address')
                pick = service.reader.scores(item)[item.row].argmax()
                items.append((sentence, int(ids[pick]), bank.index(pair[answer])))
        result.append(items)
    if len(result) != 8:
        raise ValueError('Not enough novel noun sets')
    return result


def contradiction(p: Projection, event: np.ndarray, weights: np.ndarray,
                  teacher, forced) -> dict | None:
    """After locking the outcome, seek two legal prefixes refuting any such one-color map."""
    from mqr.studies.bridge_student import unit
    d = event.shape[2]
    mask = (np.isin(PAST, _POINTS) & np.isin(NOW, _POINTS) &
            (PAST//50 != NOW//50) & (PAST%10//5 != NOW%10//5))
    pool = np.flatnonzero(mask)
    delta = unit(event[:, NOW]-event[:, PAST])
    for j in np.flatnonzero(p.residual > 1.e-6):
        col = p.owners[j]
        active = int(p.axes[col])
        linear = weights[1:1+2*d, col].reshape(2, d)
        cross = weights[1+2*d:, col].reshape(d, d)
        for k in pool[np.argsort(np.abs(p.scores[j, pool]))[:32]]:
            v = delta[active, k]
            inactive = linear[1-active]+(cross @ v if active else v @ cross)
            margin = p.scores[j, k]+delta[1-active, pool] @ inactive
            rows = []
            for polarity in (-1, 1):
                choices = []
                for z in pool[polarity*margin > 1.e-7]:
                    row = [int(PAST[k]), int(PAST[z]), int(NOW[k]), int(NOW[z])]
                    if active:
                        row = [row[i] for i in (1, 0, 3, 2)]
                    if len(set(row)) == 4 and _safe(set(row)):
                        choices.append(row)
                        break
                rows.extend(choices)
            if len(rows) != 2:
                continue
            for nonce in range(1024):
                tail = _prefix(951200000+nonce)[0][4:]
                if not all(len(set(r+tail)) == 20 and _safe(set(r+tail)) for r in rows):
                    continue
                x = np.array([r+tail for r in rows])
                actual, alt = teacher(x), forced.predict(x)
                def answer(a):
                    return np.column_stack((a.atoms[:, 0], a.follow))[:, j].tolist()
                if answer(actual) != [-1, 1] or len(set(answer(alt))) != 1:
                    raise ArithmeticError('Unverified counterexample')
                return dict(color=active, column=int(j), moves=x.tolist(),
                            reference=answer(actual), translated=answer(alt))
    return None


def run(seed: int) -> dict:
    event, forms = inputs()
    s, bank, titles, codes, root = restore(seed, event)
    blob = (DATA/f'buoy_{seed}_112.e14').read_bytes()
    ledger = json.loads((ROOT/'analysis/results/buoy_pack.json').read_text())
    if digest(blob) != next(r['saved'] for r in ledger['students'] if r['seed'] == seed):
        raise ValueError('Unexpected source')
    reader, clock = load(blob, root)
    service = Session(reader, titles, codes, clock)
    source = Encoder(s.parent.parent.parent, event).old
    base = source.book.base
    queries = [q for group in forms[:3] for q in group[:4]]
    if (clock != 112 or len(reader.slots) != 8 or base.work is not None or
            any(not base.retrieve(q)[1] for q in queries) or
            any(r.program is not None for r in base.rules) or len(base.rules) != 4):
        raise ValueError('Non-atomic or changing source')
    follow = [(base.atoms.index(base.retrieve(q)[0]), q.bias) for q in queries]
    weights = base.columns()[:, base.atoms]
    old_bytes = event.nbytes+base.w.nbytes
    def teacher(x):
        stream = FoldStream(source, len(x))
        for tick in x.T:
            stream.push(tick)
        frame = stream.finish()
        if frame.state_bytes != 516 or frame.peak_bytes != 519:
            raise ValueError('Old state accounting changed')
        return Actions(frame.bits, np.stack([sign(source.book.score(frame.base, q))
                                            for q in queries], axis=1))

    start = perf_counter()
    projection = project(event, weights, follow)
    shadow = distil(projection)
    rank = replace(shadow, exceptions=b'')
    damaged = replace(shadow, exceptions=shadow.exceptions[4:])
    seconds = perf_counter()-start
    index = 951300000+100*(seed-SEEDS[0])
    panels = tuple([draw(index+i, (i % 4)*2+4*b).moves for i in range(b*4, b*4+4)]
                   for b in (0, 1))
    start = perf_counter()
    decision, evidence = gate(projection, shadow, teacher, panels, old_bytes)
    gate_seconds = perf_counter()-start
    # Only the selected call path supplies live answers. Remaining methods are post-hoc audits.
    active = teacher if decision is None else decision.predict
    fault = certify(projection, damaged)
    if fault['passed']:
        raise ArithmeticError('Faulty replacement')
    proof = contradiction(projection, event, weights, teacher, shadow) if not decision else None
    # Supplementary direct projection after the rank-table study. Never changes its gate.
    direct = linear(projection, event.astype('<f8').tobytes(), weights, follow)
    alt, check = gate(projection, direct, teacher, panels, old_bytes)
    student = dict(seed=seed, parent=root, current=digest(blob), certificate=evidence,
                   source_bytes=old_bytes, candidate_bytes=shadow.size, rank_only=certify(projection, rank),
                   direct_bytes=direct.size, direct_check=check, event=digest(direct.event),
                   broken=fault, counterexample=proof, compile_s=seconds, gate_s=gate_seconds)
    items = prompts(seed, bank, service)
    ids, _, rules = course(seed)
    target = {TRIPLES[i]: r for i, r in zip(ids, rules)}
    batches = [draw(index+8+i, 10+2*i) for i in range(8)]
    layouts = [tuple(sorted(x[0, :20].tolist())) for x in
               ([x for g in panels for x in g]+[ep.moves for ep in batches])]
    if len(set(layouts)) != 16:
        raise ValueError('Reused layout')
    student['layouts'] = digest(np.array(layouts, dtype='u1').tobytes())
    student['prompts'] = digest(json.dumps(items).encode())
    methods = dict(active=active, source=teacher, forced=shadow.predict, rank=rank.predict)
    methods['direct'] = alt.predict if alt is not None else teacher
    totals = {name:{} for name in methods}
    done = routes = 0
    for i, (ep, batch) in enumerate(zip(batches, items, strict=True)):
        frame, output = {}, {}
        order = list(methods) if i % 2 else list(reversed(methods))
        old_y = ep.truth[:, 0, [0, 2, 1, 3]*3]
        labels = np.stack([truth(ep.truth, target[key]) for key in bank])
        picks, goals = np.array([row[1:] for row in batch]).T
        routes += int((picks == goals).sum())
        for name in order:
            t = perf_counter()
            f = methods[name](ep.moves)
            totals[name]['seconds'] = totals[name].get('seconds', 0.)+perf_counter()-t
            frame[name] = f
            all_old = np.stack([rotation(f.atoms, code) for code in codes])
            output[name] = dict(atom=f.atoms, old=f.follow, rules=all_old, current=all_old[picks])
        for name, group in output.items():
            for test, value in group.items():
                ref = output['source'][test]
                goal = dict(old=old_y, rules=labels, current=labels[goals]).get(test)
                row = totals[name].setdefault(test, dict(n=0, drift=0, correct=0, lost=0, fixed=0))
                row['n'] += value.size
                row['drift'] += int((value != ref).sum())
                if goal is not None:
                    row['correct'] += int((value == goal).sum())
                    row['lost'] += int(((value != goal) & (ref == goal)).sum())
                    row['fixed'] += int(((value == goal) & (ref != goal)).sum())
        for j, (sentence, _, expected) in enumerate(batch):
            original = service.ask(sentence, frame['active'].atoms, False, None, seed)
            act = np.where(np.array(original['answer']) == 'A', 1, -1)
            if not original['closed'] or not np.array_equal(act, output['active']['current'][j]):
                raise ArithmeticError('Actual reply differs from archive prediction')
            arena = ep.fork()
            arena.play(act)
            branch, _ = arena.reply()
            arena.finish(frame['active'].follow[np.arange(32), 2*(j % 2)+branch])
            if arena.feedback(labels[expected], np.zeros(32, dtype=bool)) or arena.complete != 32:
                raise ArithmeticError('Unfinished or billed')
            done += arena.complete
    if service.snapshot(root) != blob:
        raise ArithmeticError('Parent mutation')
    student.update(totals=totals, completed=done, routes=routes)
    print(seed, bool(decision), bool(proof), flush=True)
    return student


def main() -> None:
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, SEEDS))
    totals = {}
    for group, chosen in (('all', rows), ('retired', [r for r in rows if r['certificate']['retire']]),
                          ('kept', [r for r in rows if not r['certificate']['retire']])):
        scores = {}
        for name in rows[0]['totals']:
            values = [r['totals'][name] for r in chosen]
            scores[name] = {k:{f:sum(row[k][f] for row in values)
                            for f in ('n', 'drift', 'correct', 'lost', 'fixed')}
                            for k in ('atom', 'old', 'rules', 'current')}
            scores[name]['seconds'] = sum(v['seconds'] for v in values)
        totals[group] = dict(n=len(chosen), scores=scores,
                             **{k:sum(r[k] for r in chosen) for k in ('source_bytes', 'candidate_bytes',
                                 'routes', 'completed', 'compile_s', 'gate_s')},
                             contradictions=sum(bool(r['counterexample']) for r in chosen),
                             sampled_clean=sum(all(x['atoms']+x['follow'] == 0 for x in
                                                  r['certificate']['panels']) for r in chosen))
    result = dict(plan=digest(PLAN.read_bytes()), totals=totals, students=rows)
    (ROOT/'analysis/results/jetty_retire.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(totals['retired'])


if __name__ == '__main__':
    main()

