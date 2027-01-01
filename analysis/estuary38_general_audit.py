"""E38C. Rebuild the two real arms with a direct table and zero-bound axial guards."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random

import numpy as np

from analysis.estuary38_audit import (
    COEFF, DATA, GoBoard, I, J, MODES, ROOT, TIMES, XY, check, choice, digest, project, public,
    exam as original_exam, schedule, views,
)

PREFIX = 'estuary38_general'
AXES = COEFF[:64:2, :2]
COS2 = 2 * np.square(AXES @ COEFF[:, :2].T) - 1
MASS = np.exp(np.concatenate([7. * COS2, .6 * COS2]))
BASE = MASS / MASS.sum(1, keepdims=True)
UNIFORM = np.full(64, 1 / 64)


def replay(seed: int, mode: str, tasks: list, log: dict, exam_states: set,
           ledger: Counter, errors: Counter) -> tuple:
    """Rebuild all decisions chronologically, consuming each purchased bit after play."""
    shared = mode == 'bank'
    axis = UNIFORM
    table, normals, margins, paths, history = [], [], [], [], []
    rng = random.Random(f'court38/{seed}')
    game = 0

    def compare(key, a, b):
        err = float(np.max(abs(np.asarray(a) - np.asarray(b))))
        check(err < 1.e-8, f'{seed} {mode} game {game} {key} {err}')
        errors[key] = max(errors[key], err)

    def recall(i):
        fixed, dynamic = table[i]
        return (fixed + axis @ dynamic) / 2 if shared else fixed

    check(len(log['games']) == 21 and len(log['lessons']) == 9, 'length')
    for j in range(9):
        if not shared:
            axis = UNIFORM
        probability = BASE
        density = np.ones(128)
        evidence = np.ones(64)
        w = np.zeros(3)
        paths.append([w])
        cards = []
        rows = np.asarray(normals).reshape(-1, 64)
        bounds = .5 * np.asarray(margins)
        mixed = .5 * rows + bounds[:, None]
        styles = rng.sample(range(3), 2)
        if j % 3 == 2:
            styles.append(rng.randrange(3))
        for offset, style in enumerate(styles):
            review = offset == 2
            target = j // 3 if review else j
            time, field = tasks[target][1]
            g = log['games'][game]
            check(g['style'] == style and g['review'] is review and len(g['events']) == 8 and
                  g['history'][-2:] == [100, 100] and len(g['history']) > 48, 'schedule')
            board = GoBoard(10)
            queue = []
            for t, move in enumerate(g['history']):
                if 8 <= t <= 48 and t % 4 == 0:
                    check(board.position_key() not in exam_states, 'test state overlap')
                    queue = [public(board)] + queue[:2]
                if t not in TIMES:
                    board.play(move)
                    continue
                k = TIMES.index(t)
                record = g['events'][k]
                generator = random.Random(655000000 + seed * 1000 + game * 10 + k)
                pts = [p for p in generator.sample(range(100), 100) if board.is_legal(p)][:16]
                check(pts == record['points'] and len(pts) == 16, 'candidate order')
                x = np.column_stack((XY[pts], 1.8 * views(queue[time], pts)[field]))
                selected, value = (0, 0.) if review else choice(x, axis @ probability)
                buy = value >= .035
                order = selected if buy else 0
                left, right = int(I[order]), int(J[order])
                delta = x[right] - x[left]
                read = recall(target) if review else w
                act = int(delta @ read > 1.e-12)
                compare('gain', record['gain'], value)
                check([left, right] == record['ij'] and buy is record['buy'], 'purchase')
                check(act == record['act'] and move == pts[(left, right)[act]], 'action')
                ledger['actions'] += 1
                if not cards and not review:
                    check(act == 0, 'zero feedback tie')
                    ledger['initial_actions'] += 1
                board.play(move)
                bit = record['bit']
                check((review or buy) == (bit is not None) == (record['ns'][1] > 0) and
                      buy == (record['change'] is not None) == (record['ns'][2] > 0), 'receipt')
                if review or buy:
                    check(type(bit) is int and bit in (0, 1), 'invalid bit')
                if review:
                    ledger['review'] += 1
                    ledger['review_hits'] += int(act == bit)
                if not buy:
                    continue
                ledger['paid'] += 1
                ledger['paid_hits'] += int(act == bit)
                signed = delta if bit else -delta
                cards.append(signed)
                density /= 1. + np.exp(-4. * (COEFF @ signed))
                joint = BASE * density
                mass = joint.sum(1)
                probability = joint / mass[:, None]
                raw = axis * mass / evidence
                evidence = mass
                raw /= raw.sum()
                # A frozen half of the anchor is exactly the required lower bound.
                # In simplex coordinates only the sign of the moving half matters.
                # The finite iteration cap depends on the representation off the simplex.
                new_axis, steps = project(raw, axis, mixed, bounds, ledger, errors)
                if shared:
                    alternative, count = project(raw, axis, rows, np.zeros_like(bounds), Counter(), Counter())
                    ledger['zero_reversions'] += int(count == -1)
                    ledger['mismatched_reversions'] += int((count == -1) != (steps == -1))
                    if count != -1 and steps != -1:
                        errors['equivalent_solutions'] = max(errors['equivalent_solutions'],
                                                               float(max(abs(new_axis - alternative))))
                shortfall = float(np.max(-.5 * (rows @ new_axis), initial=0.))
                errors['mixed_shortfall'] = max(errors['mixed_shortfall'], shortfall)
                check(shortfall < 1.e-9 and new_axis.min() >= 0 and abs(new_axis.sum() - 1) < 1.e-9,
                      'guard or probability')
                ledger['guards_checked'] += len(rows)
                ledger['logged_adjustments'] += int(record['change'][2] != 0)
                ledger['reversions'] += int(steps == -1)
                check((steps == -1) == (record['change'][2] == -1), 'fallback')
                new = new_axis @ (probability @ COEFF)
                compare('movement', record['change'][:2],
                        [np.linalg.norm(new - w), np.linalg.norm(new_axis - axis)])
                w, axis = new, new_axis
                paths[-1].append(w)
            check(board.game_over, 'unfinished')
            ledger['games'] += 1
            game += 1
            if offset == 1:
                header = log['lessons'][j]
                check(len(cards) == header['paid'], 'lesson cost')
                compare('concentration', header['confidence'], axis[:32].sum())
                good = [d for d in cards if d @ w > 1.e-8]
                anchor = min(good, key=lambda d: d @ w) if good else np.zeros(3)
                compare('seal_margin', header['margin'], anchor @ w)
                dynamic = probability @ COEFF if cards else np.zeros((64, 3))
                if shared and good:
                    normals.append(dynamic @ anchor)
                    margins.append(float(anchor @ w))
                    ledger['anchors'] += 1
                table.append((w, dynamic))
                history.append(np.stack([recall(i) for i in range(j + 1)]))
    return paths, history


def exam() -> tuple:
    """Rebuild 120 grouped openings and three historical lag slices per board."""
    path = DATA / f'{PREFIX}_exam.json'
    source = json.loads(path.read_bytes())
    panels = source['panels']
    check(len(panels) == 360, 'blind panel length')
    forecast = np.empty((3, 3, 360, 16))
    labels = np.empty_like(forecast)
    menus = np.empty((360, 16), dtype=int)
    states, present = set(), set()
    for k, g in enumerate(panels):
        h, pts = g['history'], g['points']
        check(h[:8] == panels[3 * (k // 3)]['history'][:8] and len(h) == TIMES[k // 3 % 8],
              'opening order')
        check(len(set(pts)) == len(pts) == 16, 'exam candidates')
        menus[k] = pts
        ownership = np.asarray(g['ownership'])
        check(ownership.shape == (3, 100) and abs(ownership).max() <= 1.e6, 'ownership')
        board = GoBoard(10)
        for depth, move in enumerate(h, 1):
            board.play(move)
            if len(h) - depth in (0, 4, 8):
                lag = (len(h) - depth) // 4
                states.add(board.position_key())
                forecast[lag, :, k] = 1.8 * views(public(board), pts)
                labels[lag, :, k] = 1.8 * views(ownership[lag], pts) / 1.e6
        check(all(p < 100 and board.is_legal(p) for p in pts), 'blind legality')
        present.add(board.position_key())
    check(len(present) == 360, 'repeated blind state')
    return (forecast, labels, menus), states, source['inputs'], digest(path)


def grade(seed: int, tasks: list, trace: tuple, materials: tuple, ledger: Counter) -> dict:
    """Score the ordered candidate pairs. Prediction ties favor earlier candidates."""
    forecast, labels, pts = materials
    paths, history = trace
    hits = np.empty((9, 17, 120), dtype=int)
    old = np.zeros((9, 9, 120), dtype=int)
    rng = random.Random(f'axisE38:{seed}')
    center = rng.random() * np.pi
    xy = XY[pts]
    tie = pts[:, J] < pts[:, I]
    for j, (target, query, _) in enumerate(tasks):
        angle = center + rng.randrange(2) * np.pi + rng.uniform(-1., 1.) * np.pi / 12
        hand = xy @ np.array([np.cos(angle), np.sin(angle)])
        score = hand + rng.choice((-1., 1.)) * labels[target]
        truth = np.where(score[:, I] == score[:, J], tie, score[:, I] < score[:, J])
        coordinate = np.where(hand[:, I] == hand[:, J], tie, hand[:, I] < hand[:, J])
        weights = np.stack(paths[j] + [h[j] for h in history[j:]], axis=1)
        values = xy @ weights[:2] + forecast[query][..., None] * weights[2]
        pick = values[:, J] - values[:, I] > 1.e-12
        check(not pick[..., 0].any(), 'initial scores')
        correct = pick == truth[..., None]
        counts = correct.reshape(120, 360, -1).sum(1).T
        n = len(paths[j])
        hits[j, :n], hits[j, n:] = counts[:n], counts[n - 1]
        old[j:, j] = counts[n:]
        check(np.array_equal(old[j, j], hits[j, -1]), 'end mismatch')
        conflict = coordinate != truth
        ledger['coordinate_conflicts'] += int(conflict.sum())
        ledger['conflict_end_hits'] += int(correct[..., n - 1][conflict].sum())
    return dict(paid=np.array([len(p) - 1 for p in paths]), hits=hits, old=old)


def statistics(paid: np.ndarray, hits: np.ndarray, old: np.ndarray) -> dict:
    """Original sample, including zero-cost starts, all 17-coded failures and later dips."""
    den = 43200
    correct = hits.sum(3)
    revisits = old.sum(3)
    early = correct[:, :, 0]
    final = correct[:, :, -1]
    stable, drops = np.zeros_like(paid), np.zeros((len(paid), 8))
    for s, row in enumerate(paid):
        for j, budget in enumerate(row):
            series = correct[s, j, :budget + 1]
            stable[s, j] = next((k for k in range(len(series)) if 5 * min(series[k:]) >= 4 * den), 17)
            if j < 8:
                later = revisits[s, j + 1:, j]
                drops[s, j] = max(0, final[s, j] - min(later)) / den
    result = {}
    for stage, g in [('early', slice(3)), ('middle', slice(3, 6)),
                     ('late', slice(6, 9)), ('all', slice(None))]:
        start, end = early[:, g], final[:, g]
        result[stage] = dict(cost=float(paid[:, g].mean()), start=float(start.mean() / den),
                             initial=float((5 * start >= 4 * den).mean()), end=float(end.mean() / den),
                             held=float((5 * end >= 4 * den).mean()), stable=float(stable[:, g].mean()),
                             worst=float(drops[:, g].mean()))
    result['range'] = [float(early.min() / den), float(early.max() / den)]
    result['end_passes'] = int((5 * final >= 4 * den).sum())
    result['largest_drop'] = float(drops.max())
    return result


def audit() -> tuple:
    """Produce trajectories and summaries independently from the published NPZ."""
    material, states, exam_lock, exam_hash = exam()
    check(states.isdisjoint(original_exam()[1]), 'earlier blind states reused')
    text = json.loads((DATA / 'berth_text.json').read_bytes())
    language = {k: int(np.argmax(v)) for k, v in text['scores'].items()}
    ledger = {mode: Counter() for mode in MODES}
    errors = {mode: Counter() for mode in MODES}
    cases, records = {}, {m: [] for m in MODES}
    for seed in range(38301, 38319):
        path = DATA / f'{PREFIX}_games/{seed}.json'
        raw = json.loads(path.read_bytes())
        cases[str(seed)] = digest(path)
        if seed == 38301:
            lock = raw['inputs']
            check(exam_lock.items() <= lock.items(), 'exam or training source differs')
            for name, value in lock.items():
                if name not in ('engine', 'weights'):
                    check(value == digest(ROOT / name), f'source changed {name}')
        check(raw['seed'] == seed and raw['inputs'] == lock, 'mixed archives')
        tasks = schedule(seed, language)
        for mode in MODES:
            trace = replay(seed, mode, tasks, raw['arms'][mode], states, ledger[mode], errors[mode])
            records[mode].append(grade(seed, tasks, trace, material, ledger[mode]))
    arrays, metrics = {}, {}
    for mode, rows in records.items():
        data = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        metrics[mode] = statistics(**data)
        arrays.update({f'{mode}_{k}': v for k, v in data.items()})
    np.testing.assert_array_equal(arrays['bank_hits'][:, :, 0], arrays['solo_hits'][:, :, 0])
    report = dict(code=digest(Path(__file__)), helper=digest(ROOT / 'analysis/estuary38_audit.py'),
                  exam=exam_hash, cases=cases, exam_states=len(states), ledger=ledger,
                  max_abs=errors, metric=metrics)
    return report, arrays


def main() -> None:
    report, arrays = audit()
    path = DATA / f'{PREFIX}_score.npz'
    report['arrays'] = digest(path)
    with np.load(path, allow_pickle=False) as official:
        for name, value in arrays.items():
            np.testing.assert_array_equal(value, official[name])
    report['matched'] = {k: v.size for k, v in arrays.items()}
    stats = json.loads(path.with_suffix('.json').read_bytes())
    for k in ('arrays', 'cases', 'exam', 'exam_states'):
        check(stats[k] == report[k], f'wrong source {k}')
    for mode, summary in report['metric'].items():
        tally = report['ledger'][mode]
        record = stats['ledger'][mode]
        check(record['n'] == tally['games'] and record['actions'] == tally['actions'], 'actions')
        check(record['paid'] == [tally['paid_hits'], tally['paid']], 'payments')
        check(record['review'] == [tally['review_hits'], tally['review']], 'review')
        check(stats['contrast'][mode]['count'] == tally['coordinate_conflicts'] and
              stats['contrast'][mode]['hits'] == tally['conflict_end_hits'], 'conflicts')
        for stage in ('early', 'middle', 'late', 'all'):
            for k, value in summary[stage].items():
                err = abs(value - stats['estimate'][mode][stage][k][0])
                check(err < 1.e-12, f'{mode} {stage} {k} error {err}')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
