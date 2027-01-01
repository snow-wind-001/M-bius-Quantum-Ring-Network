"""E38 independent one-bit replay. No calls to the main filter, optimizer or grader."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random

import numpy as np

from analysis.berth_audit import DATA, DIST, I, J, RC, ROOT, TIMES, check, digest, schedule
from mqr.go import GoBoard

XY = RC[:, ::-1] / 4.5 - 1.
SMOOTH = np.exp(-DIST / 5.)
ANGLES = np.repeat(np.arange(64) * np.pi / 32, 2)
COEFF = np.column_stack((np.cos(ANGLES), np.sin(ANGLES), [-1., 1.] * 64))
WEIGHT = np.exp(7 * np.cos(2 * (ANGLES[:64:2, None] - ANGLES)))
PRIOR = .12 / 128 + .88 * (WEIGHT / WEIGHT.sum(axis=1, keepdims=True))
UNIFORM = np.full(32, 1 / 32)
MODES = ('bank', 'solo')


def public(board: GoBoard) -> np.ndarray:
    """Current ten-by-ten public board only. No engine information."""
    s = np.asarray(board.board, float)
    return np.tanh(1.15 * s + 1.5 * (SMOOTH @ s) / (1 + SMOOTH @ abs(s)))


def views(field: np.ndarray, points: list) -> np.ndarray:
    """Mean on the point, Manhattan neighbors and diagonals. Shape [3,16]."""
    distance = DIST[points]
    return np.stack([(distance == d) @ field / (distance == d).sum(1) for d in range(3)])


def project(raw: np.ndarray, previous: np.ndarray, a: np.ndarray, b: np.ndarray,
            tally: Counter, errors: Counter) -> tuple:
    """Dual coordinates for the probability projection. Recover simplex support by pruning."""
    violation = float(np.max(b - a @ raw, initial=0.))
    errors['prior_shortfall'] = max(errors['prior_shortfall'], violation)
    if violation == 0.:
        return raw, 0
    tally['binding_over_1e-9'] += int(violation > 1.e-9)
    multipliers = np.zeros(len(b))
    p = raw.copy()
    norms = (a * a).sum(1)
    for step in range(1, 257):
        before = p.copy()
        for i, normal in enumerate(a):
            delta = max(-multipliers[i], (b[i] - normal @ p) / norms[i])
            multipliers[i] += delta
            p += delta * normal
        # The dual stationarity condition gives the unnormalized primal coordinates.
        v = raw + multipliers @ a
        support = np.ones(len(v), dtype=bool)
        while True:
            offset = (v[support].sum() - 1.) / support.sum()
            keep = v > offset
            if np.array_equal(support, keep):
                break
            support = keep
        p = np.maximum(v - offset, 0.)
        if np.max(abs(p - before)) < 1.e-11 and np.min(a @ p - b) > -1.e-11:
            gap = float(np.max(abs(multipliers * (a @ p - b))))
            errors['complementarity'] = max(errors['complementarity'], gap)
            return p, step
    return previous, -1


def choice(x: np.ndarray, marginal: np.ndarray) -> tuple:
    """Explicitly integrate each possible binary reply and its posterior mean."""
    prob = 1 / (1 + np.exp(4 * ((x[I] - x[J]) @ COEFF.T)))
    yes, no = prob * marginal, (1 - prob) * marginal
    a, b = yes.sum(1), no.sum(1)
    gap = (yes @ COEFF) / a[:, None] - (no @ COEFF) / b[:, None]
    scores = a * b * np.square(gap).sum(1)
    selected = int(np.argmax(scores.round(11)))
    return selected, float(scores[selected])


def replay(seed: int, mode: str, tasks: list, log: dict, positions: set,
           tally: Counter, errors: Counter) -> tuple:
    """Regenerate actions, payments, posterior trajectories and sealed rows with a table."""
    def match(name, x, y):
        err = float(np.max(np.abs(np.asarray(x) - np.asarray(y)), initial=0.))
        check(err < 1.e-8, f'{seed}/{mode} game {game} {name} error {err}')
        errors[name] = max(errors[name], err)

    check(len(log['games']) == 21 and len(log['lessons']) == 9, 'ledger')
    rng = random.Random(f'court38/{seed}')
    axis = UNIFORM
    book, guards, paths, history = [], [], [], []
    game = 0
    for j in range(9):
        if mode == 'solo':
            axis = UNIFORM
        likelihood = np.ones(128)
        evidence = np.ones(32)
        conditional = PRIOR
        mean = np.zeros(3)
        cards = []
        paths.append([mean])
        styles = rng.sample(range(3), 2)
        if j % 3 == 2:
            styles.append(rng.randrange(3))
        rows = np.array([v for v, _ in guards]).reshape(-1, 32)
        bounds = np.array([b for _, b in guards])
        for num, style in enumerate(styles):
            g = log['games'][game]
            review = num == 2
            index = j // 3 if review else j
            lag, field = tasks[index][1]
            check(g['review'] is review and g['style'] == style and len(g['events']) == 8 and
                  g['history'][-2:] == [100, 100] and len(g['history']) > max(TIMES), 'schedule')
            board = GoBoard(10)
            queue = []
            for depth, point in enumerate(g['history']):
                if 8 <= depth <= 48 and depth % 4 == 0:
                    check(board.position_key() not in positions, 'blind board overlap')
                    queue = [board.copy()] + queue[:2]
                if depth not in TIMES:
                    board.play(point)
                    continue
                k = TIMES.index(depth)
                e = g['events'][k]
                rnd = random.Random(655000000 + 1000 * seed + game * 10 + k)
                pts = [p for p in rnd.sample(range(100), 100) if board.is_legal(p)][:16]
                check(pts == e['points'] and len(pts) == 16, 'menu')
                x = np.column_stack((XY[pts], .9 * views(public(queue[lag]), pts)[field]))
                order, value = (0, 0.) if review else choice(x, axis @ conditional)
                buy = value >= .035
                row = order if buy else 0
                left, right = int(I[row]), int(J[row])
                gap = x[right] - x[left]
                score = gap @ (axis @ book[index] if review else mean)
                act = int(score > 1.e-12 or (abs(score) <= 1.e-12 and pts[right] < pts[left]))
                match('gain', value, e['gain'])
                check([left, right] == e['ij'] and e['buy'] is buy, 'purchase or query')
                check(e['act'] == act and point == pts[(left, right)[act]], 'action')
                board.play(point)
                bit = e['bit']
                check((review or buy) == (bit is not None) == (e['ns'][1] > 0) and
                      buy == (e['change'] is not None) == (e['ns'][2] > 0), 'unexpected label')
                if review or buy:
                    check(type(bit) is int and bit in (0, 1), 'nonbinary label')
                tally['actions'] += 1
                if review:
                    tally['review'] += 1
                    tally['review_hits'] += int(act == bit)
                if not buy:
                    continue
                tally['paid'] += 1
                tally['paid_hits'] += int(bit == act)
                signed = gap if bit else -gap
                cards.append(signed)
                # Rebuild the conditional posterior from the entire paid prefix.
                likelihood *= 1 / (1 + np.exp(-4 * (COEFF @ signed)))
                joint = PRIOR * likelihood
                norm = joint.sum(1)
                conditional = joint / norm[:, None]
                proposal = axis * norm / evidence
                evidence = norm
                updated, steps = project(proposal / proposal.sum(), axis, rows, bounds, tally, errors)
                deficit = float(np.max(bounds - rows @ updated, initial=0.))
                check(deficit < 1.e-9 and updated.min() >= 0. and abs(updated.sum() - 1) < 1.e-9,
                      'margin or probability')
                errors['guard_deficit'] = max(errors['guard_deficit'], deficit)
                tally['guard_checks'] += len(bounds)
                tally['logged_projection'] += int(e['change'][2] > 0)
                tally['logged_fallback'] += int(e['change'][2] == -1)
                tally['dual_fallback'] += int(steps == -1)
                check((steps == -1) == (e['change'][2] == -1), 'fallback event')
                new = updated @ (conditional @ COEFF)
                if steps == -1:
                    tally['local_change_despite_fallback'] += int(np.linalg.norm(new - mean) > 1.e-12)
                match('movement', [np.linalg.norm(new - mean), np.linalg.norm(updated - axis)],
                      e['change'][:2])
                axis, mean = updated, new
                paths[-1].append(mean)
            check(board.game_over, 'unfinished game')
            tally['games'] += 1
            game += 1
            if num == 1:
                packet = conditional @ COEFF
                if mode == 'solo' or not cards:
                    packet = np.broadcast_to(mean, (32, 3))
                book.append(packet)
                header = log['lessons'][j]
                check(header['paid'] == len(cards) and header['blocks'] == j // 6 + 1, 'seal')
                good = [v for v in cards if v @ mean > 1.e-8]
                anchor = min(good, key=lambda v: v @ mean) if good else np.zeros(3)
                margin = float(anchor @ mean)
                match('seal_margin', margin, header['margin'])
                if mode == 'bank' and margin > 0:
                    guards.append((packet @ anchor, margin / 2))
                    tally['anchors'] += 1
                history.append(axis @ np.stack(book))
    return paths, history


def exam() -> tuple:
    """Reconstruct all public views and average stored ownership directly over neighbors."""
    records, exams, lock = {}, {}, None
    for path in sorted((DATA / 'estuary38_exam').glob('*.json')):
        exams[path.name] = digest(path)
        raw = json.loads(path.read_bytes())
        if lock is None:
            lock = raw['inputs']
        check(raw['inputs'] == lock, 'mixed exams')
        for key, panels in raw['panels'].items():
            check(int(key) not in records and len(panels) == 3, 'exam coverage')
            records[int(key)] = panels
    check(sorted(records) == list(range(120)), 'missing opening')
    predicted = np.empty((3, 3, 360, 16))
    teacher = np.empty_like(predicted)
    points = np.empty((360, 16), dtype=int)
    positions, current = set(), set()
    for i in range(120):
        check(len({tuple(g['history'][:8]) for g in records[i]}) == 1, 'opening mismatch')
        for style, g in enumerate(records[i]):
            k, pts, moves = 3 * i + style, g['points'], g['history']
            check(len(moves) == TIMES[i % 8] and len(set(pts)) == len(pts) == 16, 'exam menu')
            values = np.array(g['ownership'])
            check(values.shape == (3, 100) and abs(values).max() <= 1.e6, 'ownership')
            points[k] = pts
            b = GoBoard(10)
            for n, move in enumerate(moves, 1):
                b.play(move)
                if len(moves) - n in (0, 4, 8):
                    lag = (len(moves) - n) // 4
                    positions.add(b.position_key())
                    predicted[lag, :, k] = views(public(b), pts)
                    teacher[lag, :, k] = views(values[lag], pts) / 1.e6
            check(all(p < 100 and b.is_legal(p) for p in pts), 'illegal candidate')
            current.add(b.position_key())
    check(len(current) == 360, 'duplicate current board')
    return (predicted, teacher, points), positions, exams, lock


def grade(seed: int, tasks: list, trace: tuple, materials: tuple, mode: str) -> dict:
    """Group the strict comparisons by teacher-preferred point, then score student margins."""
    paths, history = trace
    visible, hidden, pts = materials
    hits = np.zeros((9, 17, 120), dtype=int)
    old = np.zeros((9, 9, 120), dtype=int)
    aux, cold = [], []
    xy = XY[pts]
    rng = random.Random(f'axisE38:{seed}')
    axis = rng.random() * np.pi
    for i, (target, query, unseen) in enumerate(tasks):
        theta = axis + rng.randrange(2) * np.pi + rng.uniform(-1., 1.) * np.pi / 12
        coeff = np.array([np.cos(theta), np.sin(theta), rng.choice((-1., 1.))])
        utility = xy @ coeff[:2] + .9 * coeff[2] * hidden[target]
        y = utility[:, :, None] - utility[:, None, :]
        better = (y > 0) | ((y == 0) & (pts[:, :, None] < pts[:, None, :]))
        check(np.all(better.sum((1, 2)) == 120), 'teacher order')
        row, win, lose = np.where(better)
        smaller = pts[row, win] < pts[row, lose]

        def correct(q, weights):
            w = np.asarray(weights).T
            scores = xy @ w[:2]
            if q is not None:
                scores += .9 * visible[q][..., None] * w[2]
            gap = scores[row, win] - scores[row, lose]
            ok = (gap > 1.e-12) | ((abs(gap) <= 1.e-12) & smaller[:, None])
            return ok.reshape(120, 360, -1).sum(1).T

        recalls = [w[i] for w in history[i:]]
        n = len(paths[i])
        values = correct(query, paths[i] + recalls)
        check(np.array_equal(values[0], smaller.reshape(120, 360).sum(1)),
              'initial choices differ from small point numbers')
        hits[i, :n] = values[:n]
        hits[i, n:] = values[n - 1]
        old[i:, i] = values[n:]
        check(np.array_equal(hits[i, -1], old[i, i]), 'seal drift')
        if mode == 'bank':
            # Point index is affine in x+10y. Separately use the original menu order at zero.
            alignment = -(coeff[0] + 10 * coeff[1]) / np.sqrt(101.)
            first = (win < lose).reshape(120, 360).sum(1)
            cold.append((alignment, first, int((y[:, I, J] == 0).sum())))
            alt = [correct(q, recalls[-1:]).sum() for q in (unseen, (0, query[1]), target)]
            alt.extend(correct(q, [coeff]).sum() for q in (query, None))
            aux.append(np.asarray(alt) / 43200)
    out = dict(paid=np.array([len(p) - 1 for p in paths]), hits=hits, old=old)
    if aux:
        out['aux'] = np.stack(aux)
    return out, cold


def cold_start(arrays: dict, records: list) -> dict:
    """Post hoc diagnostic. Replace only the zero-bit exam, keeping all real trajectories."""
    base = arrays['bank_hits'][:, :, 0].sum(-1)
    menu = np.stack([r[1] for r in records]).sum(-1).reshape(base.shape)
    alignment = np.array([r[0] for r in records]).reshape(base.shape)
    good = 5 * base >= 4 * 43200

    def describe(hits):
        return dict(mean=float(hits.mean() / 43200), min=float(hits.min() / 43200),
                    max=float(hits.max() / 43200), passed=int((5 * hits >= 4 * 43200).sum()))

    def timing(start):
        times = {}
        for mode in MODES:
            h = arrays[f'{mode}_hits'].sum(-1)
            h[:, :, 0] = start
            passed = 5 * h >= 4 * 43200
            stable = ((~passed) * np.arange(1, 18)).max(-1)
            times[mode] = stable
        delta = times['bank'] - times['solo']
        return dict(all=float(delta.mean()), late=float(delta[:, -3:].mean()))

    return dict(point_number=describe(base), menu_order=describe(menu),
                equal_teacher_pairs=sum(r[2] for r in records),
                direction_correlation=float(np.corrcoef(alignment.ravel(), base.ravel())[0, 1]),
                minimum_pass_alignment=float(alignment[good].min()) if good.any() else None,
                point_stable_delta=timing(base), menu_stable_delta=timing(menu))


def audit() -> tuple:
    """Compute both real paths from logs alone. Do not inspect the official score files."""
    text = json.loads((DATA / 'berth_text.json').read_bytes())
    lang = {k: int(np.argmax(v)) for k, v in text['scores'].items()}
    materials, positions, exams, exam_lock = exam()
    ledger = {mode: Counter() for mode in MODES}
    errors = {mode: Counter() for mode in MODES}
    cases, scores, cold = {}, {mode: [] for mode in MODES}, []
    for seed in range(38101, 38119):
        path = DATA / f'estuary38_games/{seed}.json'
        raw = json.loads(path.read_bytes())
        cases[str(seed)] = digest(path)
        if seed == 38101:
            lock = raw['inputs']
            check(exam_lock.items() <= lock.items(), 'exam and game files differ')
            for k, h in lock.items():
                if k not in ('engine', 'weights'):
                    check(digest(ROOT / k) == h, f'changed source {k}')
        check(raw['seed'] == seed and raw['inputs'] == lock, 'game versions')
        tasks = schedule(seed, lang)
        for mode in MODES:
            trace = replay(seed, mode, tasks, raw['arms'][mode], positions, ledger[mode], errors[mode])
            result, zero = grade(seed, tasks, trace, materials, mode)
            scores[mode].append(result)
            cold.extend(zero)
    arrays = {}
    for mode, rows in scores.items():
        for key in rows[0]:
            name = key if key == 'aux' else f'{mode}_{key}'
            arrays[name] = np.stack([v[key] for v in rows])
    np.testing.assert_array_equal(arrays['bank_hits'][:, :, 0], arrays['solo_hits'][:, :, 0])
    report = dict(code=digest(Path(__file__)), helper=digest(ROOT / 'analysis/berth_audit.py'),
                  ledger=ledger, max_abs=errors, cold=cold_start(arrays, cold), cases=cases,
                  exams=exams, exam_states=len(positions))
    return report, arrays


def main() -> None:
    report, arrays = audit()
    path = DATA / 'estuary38_score.npz'
    report['arrays'] = digest(path)
    report['matched'] = {}
    with np.load(path, allow_pickle=False) as official:
        for name, array in arrays.items():
            np.testing.assert_array_equal(array, official[name])
            report['matched'][name] = array.size
    stats = json.loads((DATA / 'estuary38_score.json').read_bytes())
    for key in ('cases', 'exams', 'exam_states', 'arrays'):
        check(stats[key] == report[key], f'wrong score source {key}')
    for mode, tally in report['ledger'].items():
        row = stats['ledger'][mode]
        check(row['n'] == tally['games'] and row['actions'] == tally['actions'], 'game totals')
        check(row['paid'] == [tally['paid_hits'], tally['paid']], 'payment totals')
        check(row['review'] == [tally['review_hits'], tally['review']], 'review totals')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
