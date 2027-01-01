"""E7. Action-dependent teaching with separately priced questions and future probes."""
from __future__ import annotations

import argparse
import copy
import json
from time import perf_counter

import numpy as np

from experiments.relay_online import FORMS, ROOT, TEST_LAGS, load_inputs
from experiments.relay_live import schedule as old_schedule
from mqr.studies.compose_arena import Arena, Turn, answers, panel
from mqr.studies.compose_student import Student, design, sign
from mqr.studies.relay_student import Query, phase_states

CACHE = ROOT/'.external/compose_language.npz'
MODES = dict(active={}, dense_matched=dict(policy='matched', programs=False),
             matched=dict(policy='matched'), reuse=dict(policy='reuse'),
             cheap=dict(policy='cheap'), full=dict(policy='full'), local=dict(credit=False),
             random=dict(policy='random'), dense=dict(programs=False, policy='full'),
             free=dict(protected=False), plain=dict(programs=False, prior=False, policy='full'))


def inputs() -> tuple:
    event = load_inputs()[0]
    with np.load(CACHE, allow_pickle=False) as d:
        queries = [[Query(q.astype(float), float(b)*.5, float(s)*2)
                    for q, b, s in zip(f, bf, sf)]
                   for f, bf, sf in zip(d['cue'], d['base'], d['scale'])]
    return event, queries


def curriculum(seed: int, kind: str = 'cross') -> list[tuple[int, int | None]]:
    """Learners do not see the schedule or the rule numbers."""
    if kind == 'eight':
        return old_schedule(seed)
    rng = np.random.default_rng([seed, 2027])
    old = [(int(r), None) for r in rng.permutation(4)]
    groups = [rng.permutation(np.arange(k, k+4)) for k in (8, 12, 16)]
    # Rotate the family order to balance early and late performance.
    new = [int(groups[(t+seed) % 3][t//3]) for t in range(12)]
    return old+[(r, int((r+seed//2) % 2)) for r in new]


def sample(seed: int, kind: str, event: np.ndarray) -> tuple:
    arena = Arena(seed, event)
    process, exam = (panel(arena, TEST_LAGS) for _ in range(2))
    plan = curriculum(seed, kind)
    steps = [[arena.draw((2, 6, 10, 6)[i % 4]) for i in range(8 if a is None else 4)]
             for r, a in plan]
    return plan, steps, process, exam


def balanced(truth: np.ndarray, pred: np.ndarray) -> float:
    return float(.5*(np.mean(pred[truth == 1] == 1)+np.mean(pred[truth == -1] == -1)))


def play(student: Student, event: np.ndarray, ep, rule: int, axis: int | None,
         q: Query, forms: list, reference: dict | None = None) -> dict:
    """Only ever pass the observations, requested signed answers and own actions."""
    turn = Turn(ep)
    first = student.predict(ep.states, q)
    turn.play(first)
    if reference is None:
        buy = student.request(ep.states)
    else:
        buy = (student.rng.permutation(16) < np.count_nonzero(reference['bought'])
               if student.programs else np.asarray(reference['bought']) != 0)
    second, branch = None, None
    take = np.zeros(16, dtype=bool)
    if axis is not None:
        branch, added = turn.reply()
        rules = 2*axis+branch
        moves = np.column_stack((ep.moves, added))
        k = student.search.selected
        state = phase_states(event[np.arange(moves.shape[1]) % 2, moves], (k,))[k]
        second = np.empty(16, dtype=int)
        for r in np.unique(rules):
            idx = rules == r
            second[idx], take[idx] = student.follow(design(state[idx]), forms[5][r])
        if reference is not None:
            take = student.rng.permutation(16) < np.count_nonzero(reference['follow'])
        turn.finish(second)
        y, z = turn.feedback(rule, buy, rules, take)
    else:
        y, z = turn.feedback(rule, buy)
    student.observe(ep.states, q, y, first)
    if axis is not None:
        for r in np.unique(rules):
            idx = rules == r
            student.confirm(state[idx], forms[5][r], z[idx])
    return dict(primary=first.tolist(), bought=y.tolist(), secondary=None if second is None else
                second.tolist(), follow=z.tolist(), paid=turn.paid, finished=turn.complete,
                branch=None if branch is None else branch.tolist())


def benchmark(student: Student, panel_: tuple, forms: list, tasks: list, ids: tuple) -> list:
    x = design(panel_[1][student.search.selected])
    bank = student.outputs(x)
    result = []
    for r, _ in tasks:
        truth = answers(panel_[0], r)
        entry = []
        for f in ids:
            q = forms[f][r]
            k, _ = student.retrieve(q)
            pred = sign(q.bias+(bank[:, k] if k >= 0 else np.zeros(len(x))))
            entry.append([float((pred == truth).mean()), balanced(truth, pred), k])
        result.append(entry)
    return result


def grade(row: dict, episodes: list, axis: int | None) -> None:
    """Score actions outside the interaction, including every withheld answer."""
    for trace, ep in zip(row['trace'], episodes):
        y = answers(ep.moves, row['rule'])
        x = np.asarray(trace['primary'])
        paid = np.asarray(trace['bought'])
        if not np.all((paid == 0) | (paid == y)):
            raise AssertionError('Invalid primary evidence')
        trace.update(correct=int(np.sum(x == y)),
                     balanced=balanced(y, x) if np.unique(y).size == 2 else None)
        if axis is not None:
            z = answers(ep.moves, 2*axis+np.asarray(trace['branch']))
            second = np.asarray(trace['secondary'])
            paid2 = np.asarray(trace['follow'])
            if not np.all((paid2 == 0) | (paid2 == z)) or trace['finished'] != 16:
                raise AssertionError('Invalid follow-up or unfinished case')
            trace.update(correct2=int(np.sum(z == second)), both=int(np.sum((z == second) & (x == y))))


def run(seed: int, mode: str, event: np.ndarray, forms: list, data: tuple, *,
        dev: bool = False, reset: bool = False, reference: dict | None = None,
        factory: type[Student] = Student, export: bool = False, pooled: bool = False) -> dict:
    plan, steps, process, terminal = data
    if (reference is not None) != mode.endswith('matched'):
        raise ValueError('Matched arms alone require a count reference')
    student = factory(seed=seed, **MODES[mode])
    logs, tracks = [], []
    seconds = 0.
    prior = None
    for i, (r, axis) in enumerate(plan):
        if reset and axis is not None:
            if prior is None:
                prior = copy.deepcopy(student)
            student = copy.deepcopy(prior)
        # Fixed full warm-up for the four initial lessons of the long curriculum.
        student.policy = 'full' if len(plan) == 16 and i < 4 else MODES[mode].get('policy', 'active')
        student.begin()
        trace = []
        curve = [benchmark(student, process, forms, [(r, axis)], (0,))[0][0][1]]
        for j, ep in enumerate(steps[i]):
            q = forms[FORMS[j % 4]][r]
            start = perf_counter()
            ref = None if reference is None else reference['lessons'][i]['trace'][j]
            record = play(student, event, ep, r, axis, q, forms, ref)
            seconds += perf_counter()-start
            trace.append(record)
            # Independent process panel, no feedback to the controller.
            x = design(process[1][student.search.selected])
            truth = answers(process[0], r)
            curve.append(balanced(truth, sign(student._predict(x, student.work['shadow'], forms[0][r]))))
        start = perf_counter()
        decision = student.publish()
        if not dev and mode == 'active' and seed in (7301, 7401) and not reset:
            from mqr.studies.compose_checkpoint import dump, load
            import hashlib
            version = hashlib.sha256(CACHE.read_bytes()+(ROOT/'.external/bridge_qwen.npz').read_bytes()).hexdigest()
            blob = dump(student, version)
            student = load(blob, version)
            if i == len(plan)-1:
                (ROOT/'.external'/f'compose_student_{seed}.bin').write_bytes(blob)
        seconds += perf_counter()-start
        current = benchmark(student, process, forms, plan[:i+1], (0,))
        tracks.append([])
        for k, scores in enumerate(current):
            tracks[k].append(scores[0][1])
        primary = sum(np.count_nonzero(h['bought']) for h in trace)
        follow = sum(np.count_nonzero(h['follow']) for h in trace)
        fees = np.cumsum([0]+[h['paid'] for h in trace])
        hit = next((int(n) for n, s in zip(fees, curve) if s >= .80), None)
        logs.append(dict(rule=r, axis=axis, trace=trace, decision=decision, curve=curve, hit=hit,
                         primary=primary, paid=primary+follow, post=current[-1][0][1]))
        if reset and axis is not None:
            logs[-1]['fresh_end'] = benchmark(student, terminal, forms, [(r, axis)], (0,))[0][0][1]
    if export:
        import hashlib
        from mqr.studies.compose_checkpoint import dump
        version = hashlib.sha256(CACHE.read_bytes()+(ROOT/'.external/bridge_qwen.npz').read_bytes()).hexdigest()
        (ROOT/'.external'/f'compose_student_{seed}.bin').write_bytes(dump(student, version))
    for row, eps, (_, a) in zip(logs, steps, plan):
        grade(row, eps, a)
    if reset:
        return dict(seed=seed, mode='reset', lessons=logs)
    ids = (0,) if dev else (0, 1, 2, 3, 4, 5, 6, 7)
    end = benchmark(student, terminal, forms, plan, ids)
    old = [i for i, (_, a) in enumerate(plan) if a is None]
    new = [i for i, (_, a) in enumerate(plan) if a is not None]
    rows = [logs[i] for i in new]
    traces = [t for z in rows for t in z['trace']]
    if sum(z['paid'] for z in logs) != student.paid+student.follow_paid:
        raise AssertionError('Unreconciled labels')
    loss = max(t[0]-min(t) for t in tracks)
    old_loss = max(tracks[i][0]-min(tracks[i]) for i in old)
    def avg(items):
        return float(np.mean(list(items)))
    if pooled or any(t['balanced'] is None for t in traces):
        # Only dispersed training can contain a single-class window. Pool by lesson.
        for i in new:
            y = np.concatenate([answers(ep.moves, logs[i]['rule']) for ep in steps[i]])
            p = np.concatenate([np.asarray(t['primary']) for t in logs[i]['trace']])
            if np.unique(y).size != 2:
                raise RuntimeError('Missing class throughout a lesson')
            logs[i]['pooled_balanced'] = balanced(y, p)
    joint = (all(z['decision']['operation'] != 'freeze' for z in logs)
             and min(v[0][1] for v in end) >= .80 and old_loss <= .05
             and min(min(tracks[i]) for i in old) >= .80)
    m = dict(total=student.paid+student.follow_paid, new=sum(z['paid'] for z in rows),
             primary=sum(z['primary'] for z in rows), follow=student.follow_paid,
             first=avg(t['correct']/16 for t in traces), balanced=(avg(z['pooled_balanced'] for z in rows)
                if 'pooled_balanced' in rows[0] else avg(t['balanced'] for t in traces)),
             both=avg(t['both']/16 for t in traces), follow_accuracy=avg(t['correct2']/16 for t in traces),
             end=avg(end[i][0][1] for i in new), old=avg(end[i][0][1] for i in old),
             old_loss=old_loss, loss=loss, joint=int(joint), held=int(joint and loss <= .05
                    and min(map(min, tracks)) >= .8), reached=avg(z['hit'] is not None for z in rows),
             wait=avg(128 if z['hit'] is None else z['hit'] for z in rows),
             tables=sum(z['decision']['operation'] == 'table' for z in rows),
             freezes=sum(z['decision']['operation'] == 'freeze' for z in logs),
             changes=sum(z['decision']['shadow_changes'] for z in rows),
             length=sum(z['decision']['step'] for z in logs), complete=sum(t['finished'] for t in traces))
    if not dev:
        m.update(trained=avg(end[i][j][1] for i in new for j in (1, 2)),
                 words=avg(end[i][j][1] for i in new for j in (3, 4)),
                 coordinates=avg(end[i][5][1] for i in new),
                 fresh=avg(end[i][j][1] for i in new for j in (6, 7)),
                 strict=int(joint and min(item[1] for row in end for item in row) >= .8))
    return dict(seed=seed, mode=mode, metrics=m, lessons=logs, tracks=tracks, end=end,
                gate=student.search.selected, cost=student.cost(), seconds=seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--kind', choices=('eight', 'cross'), default='cross')
    parser.add_argument('--modes', nargs='+', default=['active'])
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    event, forms = inputs()
    data = sample(args.seed, args.kind, event)
    rows = []
    for m in args.modes:
        row = run(args.seed, 'active' if m == 'reset' else m, event, forms, data,
                  dev=args.dev, reset=m == 'reset', reference=(next(r for r in rows
                      if r['mode']=='active') if m.endswith('matched') else None))
        rows.append(row)
        if m != 'reset':
            print(args.seed, m, {k:round(v, 4) for k, v in row['metrics'].items()}, flush=True)
    tag = 'dev' if args.dev else 'main'
    target = ROOT/'.external'/f'compose_{tag}_{args.kind}_{args.seed}.json'
    target.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    main()
