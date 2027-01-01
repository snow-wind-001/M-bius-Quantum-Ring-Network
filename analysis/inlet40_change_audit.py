"""E40B independent dense-metric replay and public-board diagnostics. No model calls."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import random

import numpy as np

from analysis.inlet40_audit import DATA, TIMES, check, menu
from analysis.sound39_audit import reconstruct, verify_gates
from analysis.sound39_choice_audit import FILTER, KERNEL, features
from mqr.go import GoBoard

MODES = ('bank', 'solo', 'weights')
LEFT, RIGHT = np.triu_indices(16, 1)
OPS = (FILTER * 12).round().astype(np.int64)
START = np.array([.25] * 4 + [0.] * 4)


def tasks(seed: int) -> list:
    """Recover only course targets and the student's selected query, in separate columns."""
    doc = json.loads((DATA / 'inlet40_words_routes.json').read_bytes())
    rng = random.Random(f'pair37:{seed}')
    times, spaces = rng.sample(range(3), 3), rng.sample(range(3), 3)
    for _ in range(6):
        rng.sample(range(3), 3)
    order = [3*times[i] + spaces[(i+offset) % 3]
             for offset in rng.sample(range(3), 3) for i in rng.sample(range(3), 3)]
    phrasing = random.Random(f'text40/{seed}').sample(range(12), 9)
    return [(j, 3*t+s) for j, p in zip(order, phrasing)
            for t, s in [doc['routes']['online'][j][p]]]


def public(b: GoBoard) -> np.ndarray:
    """Rebuild the eight channels from the board using an independent feature routine."""
    stones = np.array(b.board, float)
    adjacent = FILTER[1] @ stones
    wide = KERNEL[-1] @ stones / (1 + KERNEL[-1] @ abs(stones))
    four = features(b, list(range(100)), 0)[:, 2:] / .9
    return np.column_stack([four, stones, adjacent, np.tanh(2*adjacent), np.tanh(2*wide)])


def vectors(states: list, query: int, points: list) -> np.ndarray:
    lag, area = divmod(query, 3)
    f = states[-1] - states[-1-lag] if lag else states[-1]
    return FILTER[area, points] @ f


def panel() -> tuple:
    """Recompute teacher ranks using integer sums over neighborhoods and explicit tie-breaking."""
    rows = json.loads((DATA/'inlet40_change_exam.json').read_bytes())['panels']
    check(len(rows) == 360, 'exam size')
    positions, ends = set(), set()
    views = np.empty((9, 360, 16, 8))
    labels = np.zeros((9, 360, 120), bool)
    ties = np.zeros_like(labels)
    for j, row in enumerate(rows):
        b, states = GoBoard(10), []
        h = row['history']
        check(len(h) == TIMES[(1440+j//3) % 8], 'exam depth')
        for t, action in enumerate(h, 1):
            b.play(action)
            if len(h) - t in (8, 4, 0):
                positions.add(b.position_key())
                states.append(public(b))
        ends.add(b.position_key())
        p = np.array(row['points'])
        check(len(set(p)) == 16 and all(b.is_legal(int(i)) for i in p), 'exam menu')
        raw = np.asarray(row['ownership'])
        check(raw.shape == (3, 100) and raw.dtype.kind in 'iu', 'teacher field')
        for q in range(9):
            lag, area = divmod(q, 3)
            views[q, j] = vectors(states, q, row['points'])
            field = raw[0] if not lag else raw[0]-raw[lag]
            scores = OPS[area, p] @ field
            ties[q, j] = scores[LEFT] == scores[RIGHT]
            # 100 times the integer score exceeds every possible secondary-key difference.
            rank = 100*scores - p
            labels[q, j] = rank[RIGHT] > rank[LEFT]
    check(len(ends) == 360, 'nonunique final exam board')
    return positions, views, labels, ties


def optimize(h: np.ndarray, rhs: np.ndarray, anchors: list) -> tuple:
    """Solve the joint primal/dual block system in dense coordinates."""
    raw = np.linalg.solve(h, rhs)
    if not anchors or all(z @ raw >= m - 1.e-12 for z, m in anchors):
        return raw, raw, 0
    for n in range(1, len(anchors)+1):
        for group in combinations(anchors, n):
            z, m = zip(*group)
            z = np.array(z)
            matrix = np.block([[h, -z.T], [z, np.zeros((n, n))]])
            try:
                v = np.linalg.solve(matrix, np.r_[rhs, m])
            except np.linalg.LinAlgError:
                continue
            if v[8:].min() >= -1.e-11 and all(a @ v[:8] >= y - 1.e-10 for a, y in anchors):
                return v[:8], raw, n
    raise ArithmeticError('No feasible projected update')


def replay(seed: int, arm: dict, mode: str, course: list, exam: set) -> tuple:
    """Audit all paid and skipped decisions using FIFO states, a dense Gram matrix and a table."""
    check(len(arm['games']) == 21 and len(arm['lessons']) == 9, 'course length')
    rng = random.Random(f'change40/{seed}')
    w = START.copy()
    anchors, stored, paths, ceilings = [], [], [], []
    counts = Counter()
    index = 0

    def recall(k):
        return stored[k] if mode == 'solo' else (stored[k]+w)/2

    for i in range(9):
        if mode == 'solo':
            w = START.copy()
        if i == 0 or mode != 'bank':
            h = 4*np.eye(8)
            rhs = 4*w
        paths.append([w.copy()])
        ceilings.append(float(1/np.linalg.eigvalsh(h).min()))
        rows = []
        unbilled = Counter()
        styles = rng.sample(range(3), 2)
        if i % 3 == 2:
            styles.append(rng.randrange(3))
        for g, style in enumerate(styles):
            review = g == 2
            target, query = course[i//3 if review else i]
            game = arm['games'][index]
            check(game['style'] == style and game['review'] is review and len(game['events']) == 8
                  and len(game['history']) > 48 and game['history'][-2:] == [100, 100], 'game')
            board = GoBoard(10)
            opening = random.Random(330000000 + (18000000+seed)*100 + index)
            states = []
            for t, move in enumerate(game['history']):
                if t < 8:
                    check(menu(board, opening, 1) == [move], 'opening')
                if 8 <= t <= 48 and t % 4 == 0:
                    check(board.position_key() not in exam, 'exam leakage')
                    states.append(public(board))
                if t in TIMES:
                    k = TIMES.index(t)
                    e = game['events'][k]
                    pts = menu(board, random.Random(675000000 + 1000*seed + index*10 + k), 16)
                    check(pts == e['points'], 'random menu')
                    x = vectors(states, query, pts)
                    order, buy, gain = 0, False, 0.
                    if not review:
                        diff = x[RIGHT] - x[LEFT]
                        z = diff / np.maximum(.30, np.linalg.norm(diff, axis=1))[:, None]
                        value = np.einsum('ij,jk,ik->i', z, np.linalg.inv(h), z) / (1 + 5*(z @ w)**2)
                        best = int(np.argmax(value.round(10)))
                        gain = float(value[best])
                        buy = gain >= .15
                        order = best if buy else 0
                        if not buy:
                            denominator = 1 + 5*(z @ w)**2
                            unbilled['below_leverage'] += int(np.max(value*denominator) < .15)
                            unbilled['reset_would_pay'] += int(np.max((z*z).sum(1)/4/denominator) >= .15)
                            unbilled['opportunities'] += 1
                    a, b = int(LEFT[order]), int(RIGHT[order])
                    act = int((x[b]-x[a]) @ (recall(i//3) if review else w) > 1.e-12)
                    check(e['ij'] == [a, b] and abs(gain-e['gain']) < 1.e-8 and act == e['act']
                          and pts[b if act else a] == move and e['buy'] is buy, 'live action')
                    board.play(move)
                    bit = e['bit']
                    asked = review or buy
                    calls = (1 + int(target >= 3)) * int(asked)
                    check((type(bit) is int and bit in (0, 1)) if asked else bit is None, 'verdict')
                    check(e['calls'] == calls and (e['change'] is not None) == buy
                          and (e['ns'][1] > 0) == asked and (e['ns'][2] > 0) == buy, 'fees')
                    counts['events'] += 1
                    if asked:
                        key = 'review' if review else 'training'
                        counts[key] += 1
                        counts[key+'_calls'] += calls
                        counts[key+('_change' if target >= 3 else '_level')] += 1
                        counts[key+'_correct'] += int(bit == act)
                    if buy:
                        card = (2*bit-1) * z[order]
                        rows.append(card)
                        h += np.outer(card, card)
                        rhs += card
                        new, raw, n = optimize(h, rhs, [] if mode == 'solo' else anchors)
                        step = [np.linalg.norm(new-w), np.linalg.norm(raw-w), n]
                        np.testing.assert_allclose(step, e['change'], rtol=0., atol=1.e-8)
                        w = new
                        paths[-1].append(w.copy())
                        counts['projected'] += int(n > 0)
                        for r, floor in anchors:
                            counts['checks'] += 1
                            check((r @ w >= floor-1.e-8) or mode == 'solo', 'protected margin')
                else:
                    board.play(move)
            check(board.game_over, 'incomplete')
            index += 1
            if g == 1:
                if not rows:
                    counts.update(unbilled)
                    if i >= 6:
                        counts.update({'late_'+k: v for k, v in unbilled.items()})
                stored.append(w.copy())
                good = [r for r in rows if r @ w > 2.e-9]
                floor = 0.
                if good:
                    row = min(good, key=lambda r: round(float(r @ w), 10))
                    floor = row @ w/2
                    anchors.append((row, floor))
                logged = arm['lessons'][i]
                check(logged['paid'] == len(rows) and abs(floor-logged['margin']) < 1.e-8,
                      'sealed lesson')
                np.testing.assert_allclose(w, logged['weights'], atol=1.e-8, rtol=0.)
    counts['registered'] = len(anchors)
    return counts, paths, ceilings


def grade(course: list, paths: list, mode: str, views: np.ndarray, truth: np.ndarray) -> tuple:
    """Use feature differences directly, independently re-evaluating all old and new prefixes."""
    paid = np.array([len(p)-1 for p in paths])
    hits = np.empty((9, 17, 120), dtype=np.int64)
    old = np.zeros((9, 9, 120), dtype=np.int64)
    for i, (target, q) in enumerate(course):
        current = np.array(paths[i])
        earlier = current[-1]
        retained = np.array([earlier if mode == 'solo' else .5*(p[-1]+earlier) for p in paths[i:]])
        x = views[q]
        diff = (x[:, RIGHT] - x[:, LEFT]).reshape(-1, 8)
        weights = np.vstack((current, retained))
        correct = ((diff @ weights.T > 1.e-12) == truth[target].reshape(-1, 1))
        count = correct.reshape(120, 360, -1).sum(1).T
        hits[i] = count[np.minimum(np.arange(17), paid[i])]
        old[i:, i] = count[len(current):]
    return dict(hits=hits, paid=paid, old=old, end=np.array([p[-1] for p in paths]))


def diagnostic(data: dict, correct: np.ndarray, targets: np.ndarray, ceilings: list) -> dict:
    """Report zero-bill transfer, newly attained skills and unmet needs separately."""
    cell = reconstruct(data)
    quiet = cell['zero_paid']
    learned = cell['held'] & ~cell['initial']
    check(np.all(cell['start'][quiet] == cell['end'][quiet]), 'unbilled change')
    late = np.broadcast_to(np.arange(9) >= 6, quiet.shape)
    history = targets > 0
    cap = np.array(ceilings) < .15
    check(not (cap & ~quiet).any(), 'impossible purchase')
    result = {}
    for label, mask in dict(all=np.ones_like(quiet), early=~late & (np.arange(9) < 3),
                            late=late, level=~history, change=history, late_change=late & history,
                            correct_route=correct, wrong_route=~correct,
                            late_correct=late & correct, late_wrong=late & ~correct).items():
        n = int(mask.sum())
        result[label] = dict(
            n=n, paid=int(cell['cost'][mask].sum()), initial=int(cell['initial'][mask].sum()),
            first_reached=int(cell['reached'][mask].sum()), held=int(cell['held'][mask].sum()),
            newly_held=int(learned[mask].sum()), lost=int(cell['lost'][mask].sum()),
            zero=int(quiet[mask].sum()), zero_failed=int((quiet & ~cell['held'])[mask].sum()),
            spectral_lock=int(cap[mask].sum()),
            **{k: float(cell[k][mask].mean()) if n else None for k in ('n80', 'stable', 'start', 'end')})
    result['worst'] = float(cell['worst'].mean())
    result['trailing_unpaid'] = np.logical_and.accumulate(quiet[:, ::-1], axis=1).sum(1).tolist()
    return result


def fixed_routes(data: dict, views: np.ndarray, truth: np.ndarray, targets: np.ndarray,
                 query: np.ndarray) -> dict:
    """Untrained and retained weights at observed and literal routes on the same questions."""
    score = {}
    for which, route in [('actual', query), ('literal', targets)]:
        for name, w in [('prior', np.broadcast_to(START, data['end'].shape)), ('learned', data['end'])]:
            results = np.zeros(targets.shape)
            for i, j in np.ndindex(targets.shape):
                y = views[route[i, j]] @ w[i, j]
                pred = y[:, RIGHT]-y[:, LEFT] > 1.e-12
                results[i, j] = np.mean(pred == truth[targets[i, j]])
            score[which+'_'+name] = results
    np.testing.assert_allclose(score['actual_learned'], data['hits'][:, :, -1].sum(-1)/43200,
                               rtol=0., atol=1.e-12)
    late = np.broadcast_to(np.arange(9) >= 6, query.shape)
    zero = data['paid'] == 0
    missed = late & zero & (score['actual_learned'] < .8)
    groups = dict(all=np.ones_like(zero), quiet=zero, late_quiet=zero & late, late_missed=missed,
                  level=targets < 3, change=targets >= 3, change_right=(targets >= 3) & (targets==query))
    return {name: dict(n=int(g.sum()), route_wrong=int((g & (query != targets)).sum()),
                       **{key: dict(end=float(v[g].mean()) if g.any() else None,
                                    held=int((v[g] >= .8).sum())) for key, v in score.items()})
            for name, g in groups.items()}


def audit() -> dict:
    """Rebuild scores from public trajectories, verify the original files if present."""
    exam = DATA/'inlet40_change_exam.json'
    pos, views, truth, ties = panel()
    report = DATA/'inlet40_change_score.json'
    stats = json.loads(report.read_bytes()) if report.exists() else None
    if stats:
        verify_gates(stats)
        check(sha256(exam.read_bytes()).hexdigest() == stats['exam'], 'exam hash')
        np.testing.assert_array_equal(ties.sum((1, 2)), stats['ties'])
        np.testing.assert_array_equal(truth.sum((1, 2)), stats['teacher_second'])
        check(len(pos) == stats['exam_states'], 'held-out positions')
    rows = {m: [] for m in MODES}
    bills = {m: Counter() for m in MODES}
    ceilings = {m: [] for m in MODES}
    lesson = []
    for seed in range(40201, 40219):
        source = (DATA/'inlet40_change_games'/f'{seed}.json').read_bytes()
        record = json.loads(source)
        check(seed == record['seed'] and set(record['arms']) == set(MODES), 'live sample')
        if stats:
            check(sha256(source).hexdigest() == stats['cases'][str(seed)], 'receipt hash')
        if seed == 40201:
            keys = record['inputs']
            cues = DATA/'inlet40_words_routes.json'
            check(sha256(cues.read_bytes()).hexdigest() == keys['analysis/results/'+cues.name],
                  'cue hash')
        check(record['inputs'] == keys, 'differing contracts')
        course = tasks(seed)
        lesson.append(course)
        for m in MODES:
            counts, paths, caps = replay(seed, record['arms'][m], m, course, pos)
            bills[m].update(counts)
            ceilings[m].append(caps)
            rows[m].append(grade(course, paths, m, views, truth))
            if m != 'bank':
                for j in range(2):
                    a, b = [record['arms'][name]['games'][j] for name in ('bank', m)]
                    check(a['history'] == b['history'], 'initial course')
                    for x, y in zip(a['events'], b['events'], strict=True):
                        check(all(x[k] == y[k] for k in ('act', 'bit', 'points', 'ij', 'buy')),
                              'different first decision')
    npz = report.with_suffix('.npz')
    targets, query = np.array(lesson).transpose(2, 0, 1)
    if stats:
        check(sha256(npz.read_bytes()).hexdigest() == stats['arrays'], 'array hash')
        np.testing.assert_array_equal(targets//3, stats['tasks'])
        check(int((targets == query).sum()) == stats['language']['online'], 'semantic queries')
    out = dict(scores_checked=bool(stats), games=18*21*3, exam_states=len(pos), exam_calls=1080,
               fees=bills, outcomes={})
    for m in MODES:
        data = {k: np.stack([row[k] for row in rows[m]]) for k in rows[m][0]}
        out['outcomes'][m] = diagnostic(data, targets == query, targets//3, ceilings[m])
        if m == 'bank':
            out['frozen_readout'] = fixed_routes(data, views, truth, targets, query)
        if stats:
            with np.load(npz, allow_pickle=False) as stored:
                for k, v in data.items():
                    np.testing.assert_allclose(v, stored[m+'_'+k], rtol=0, atol=1.e-8 if k=='end' else 0)
            c = bills[m]
            bill, guard = stats['ledger'][m], stats['guards'][m]
            for label, key in [('training', 'paid'), ('review', 'review')]:
                check([c[label+'_correct'], c[label]] == bill[key] and
                      c[label+'_calls'] == bill[label+'_calls'], 'bill mismatch')
            check(c['checks'] == guard['checks'] and c['registered'] == guard['registered']
                  and guard['breached'] == 0, 'guard counts')
            for k in ('change', 'level'):
                for field in ('start', 'end', 'stable'):
                    np.testing.assert_allclose(out['outcomes'][m][k][field],
                                               stats['split'][k][m]['own'][field][0], atol=1.e-12)
    return out


if __name__ == '__main__':
    print(json.dumps(audit(), indent=1, allow_nan=False))
