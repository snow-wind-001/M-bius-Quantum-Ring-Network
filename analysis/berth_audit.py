"""E37 independent audit of keep. Run from the root with python -m analysis.berth_audit."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from experiments.berth_text import CUES
from mqr.go import GoBoard

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'analysis/results'
TIMES = (16, 20, 24, 28, 32, 36, 40, 48)
PRICE = 1.602312828175286
D = 106
I, J = np.triu_indices(16, 1)
RC = np.indices((10, 10)).reshape(2, 100).T
DIST = np.square(RC[:, None] - RC).sum(2)
EDGE = np.minimum(RC, 9 - RC).min(1)
CONTACT = (DIST == 1).astype(float)
MEAN = CONTACT / CONTACT.sum(1, keepdims=True)
K = np.exp(-DIST / np.array([1., 2., 5., 10., 20., 40.])[:, None, None])


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def schedule(seed: int, language: dict) -> list:
    """Regenerate the Latin square, then decode both sets of phrases from raw scores."""
    rng = random.Random(f'pair37:{seed}')
    times, spaces = [rng.sample(range(3), 3) for _ in range(2)]
    piles = [[rng.sample(group[:3], 3) for group in axis] for axis in CUES]
    result = []
    for shift in rng.sample(range(3), 3):
        for i in rng.sample(range(3), 3):
            target = times[i], spaces[(shift + i) % 3]
            query = tuple(language[piles[a][k].pop()] for a, k in enumerate(target))
            unseen = tuple(language[CUES[a][k][3]] for a, k in enumerate(target))
            result.append((target, query, unseen))
    check(len({t for t, _, _ in result}) == 9, 'curriculum repeats a task')
    return result


def features(board: GoBoard) -> np.ndarray:
    """Rebuild the 106 public features at all 100 points from a legal prefix."""
    s = np.asarray(board.board, dtype=float)
    recent = board.move_history[-1:-9:-1]
    check(board.to_play == 1 and len(recent) == 8 and max(recent) < 100, 'bad prefix')
    chains = np.zeros((100, 4))
    alive = np.zeros(100)
    for i in np.flatnonzero(s):
        group, libs = board._group_and_liberties(board.board, int(i))
        n = len(libs)
        chains[i] = s[i] * np.array([n == 1, n == 2, min(5, n) / 5., np.log1p(len(group))])
        alive[i] = s[i] * min(3, n) / 3.
    smooth = K @ s
    norm = np.sqrt(K.sum(2))
    normalized = smooth / (1 + K @ abs(s))
    reach = (K @ chains / norm[..., None]).transpose(1, 0, 2).reshape(100, 24)
    moves = np.cumsum(K[[0, 2, 4]][:, :, recent] * ([-1., 1.] * 4), axis=2)
    memory = (moves[:, :, [0, 1, 3, 7]] / np.sqrt([1, 2, 4, 8])).transpose(1, 0, 2)
    base = np.column_stack((smooth[2] / 4, s, normalized.T, (smooth / norm).T, reach,
                            .1 * memory.reshape(100, 12)))
    adj, density, empty, edge = CONTACT @ alive, CONTACT @ abs(s), 1 - abs(s), EDGE == 0
    z = smooth[1:4].T
    gates = np.column_stack((normalized[::2].T, np.tanh(.7 * z), adj / 3))
    parts = [alive, CONTACT @ s, adj, density, empty, edge]
    parts.extend(np.tanh(a * z) for a in (1., 2., .5))
    parts.extend(gates * a[:, None] for a in (empty, edge, np.minimum(1., EDGE / 2), density / 4))
    wave = alive
    for depth in range(1, 11):
        wave = alive + empty * (MEAN @ wave)
        if depth in (1, 2, 4, 6, 10):
            parts.extend((wave, np.tanh(3 * wave)))
    parts.extend((K[2] @ alive / 4, K[1] @ alive / 3, np.tanh(2 * (MEAN @ alive))))
    return np.column_stack((base, .45 * np.column_stack(parts)))


def view(x: np.ndarray, points: list, field: int) -> np.ndarray:
    return np.stack([x[DIST[p] == field].mean(0) for p in points])


def ranks(card: list) -> np.ndarray:
    check(len(card) == 16 and all(type(v) is int for v in card) and
          sorted(set(card)) == list(range(len(set(card)))), 'invalid dense ranks')
    return np.asarray(card)


def gain(x: np.ndarray, w: np.ndarray, h: np.ndarray, z: np.ndarray) -> float:
    """Full log determinant difference in the free subspace, without the menu shortcut."""
    diff = x[I] - x[J]
    scale = np.cosh(2 * (diff @ w)) * np.sqrt(480.)
    a = (diff @ z) / scale[:, None]
    b = z.T @ h @ z
    before, after = (np.diag(np.linalg.cholesky(v)) for v in (b, b + a.T @ a))
    return float(2 * np.log(after / before).sum())


def fit(cases: list, center: np.ndarray, h: np.ndarray, z: np.ndarray) -> tuple:
    """Reduced Newton solve on ker(C) using one winner-minus-loser row per strict pair."""
    signed = np.concatenate(cases)
    f = signed @ z
    offset = signed @ center
    penalty = z.T @ h @ z
    u = np.zeros(z.shape[1])
    cuts = 0

    def loss(v):
        return .5 * v @ penalty @ v + np.logaddexp(0., -4 * (offset + f @ v)).sum() / 1920.

    for iteration in range(1, 31):
        logit = 2 * (offset + f @ u)
        grad = penalty @ u + ((np.tanh(logit) - 1) @ f) / 960.
        scale = np.sqrt(480.) * np.cosh(logit)
        weighted = f / scale[:, None]
        step = np.linalg.solve(penalty + weighted.T @ weighted, -grad)
        residual = float(np.linalg.norm(step))
        if residual < 1.e-6:
            full = signed / scale[:, None]
            return center + z @ u, h + full.T @ full, (iteration, residual, cuts)
        a = 1.
        while loss(u + a * step) > loss(u) + 1.e-4 * a * (grad @ step):
            cuts += 1
            a *= .5
            check(a >= 1.e-10, 'no feasible descent')
        u += a * step
    raise ArithmeticError('audit iteration limit')


def replay(seed: int, log: dict, tasks: list, tally: Counter, errors: Counter,
           test_positions: set) -> list:
    """Build a paid weight path per task using a short FIFO and a list of sealed vectors."""
    w, h = np.eye(D)[0], .01 * np.eye(D)
    fixed, margins, paths = [], [], []
    styles = random.Random(f'fill/{seed}')
    games = log['games']
    check(len(games) == 30 and len(log['counts']) == 9, 'length')
    game = 0

    def compare(name, a, b):
        error = float(np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0.))
        errors[name] = max(errors[name], error)
        check(error < 1.e-8, f'{seed} game {game} {name} error {error}')

    for lesson in range(9):
        c = np.array(fixed).reshape(-1, D)
        z = np.linalg.svd(c, full_matrices=True)[2][len(c):].T
        center, base = w, h
        cases, candidates = [], []
        paths.append([w])
        for number in range(3 + int(lesson % 3 == 2)):
            review = number == 3
            if review:
                style = styles.randrange(3)
            else:
                if number == 0:
                    order = styles.sample(range(3), 3)
                style = order[number]
            g = games[game]
            history = g['history']
            check(g['review'] is review and g['style'] == style and len(g['events']) == 8 and
                  history[-2:] == [100, 100] and len(history) > max(TIMES), 'game schedule')
            index = lesson // 3 if review else lesson
            lag, field = tasks[index][1]
            board = GoBoard(10)
            queue = []
            for t, move in enumerate(history):
                if 8 <= t <= 48 and t % 4 == 0:
                    queue = [board.copy()] + queue[:2]
                if t not in TIMES:
                    board.play(move)
                    continue
                check(all(p.position_key() not in test_positions for p in queue), 'test overlap')
                k = TIMES.index(t)
                e = g['events'][k]
                rng = random.Random(724000000 + 1000 * seed + 10 * game + k)
                menu = [p for p in rng.sample(range(100), 100) if board.is_legal(p)][:16]
                check(menu == e['points'] and len(menu) == 16, 'wrong menu')
                x = view(features(queue[lag]), menu, field)
                read = (w + paths[index][-1]) / 2 if review else w
                pair = x[1] - x[0]
                delta = float(pair @ read)
                act = int(delta > 0 or (delta == 0 and menu[1] < menu[0]))
                check(act == e['act'] and move == menu[act], 'wrong action')
                compare('action_margin', delta, e['margin'])
                offer = not review and game % 2 == k % 2
                check((e['score'] is not None) == offer, 'purchase opportunity')
                buy = False
                if offer:
                    value = gain(x, w, h, z)
                    compare('logdet', value, e['score'])
                    buy = value >= PRICE
                    tally['offers'] += 1
                check(buy is e['buy'], 'price decision')
                board.play(move)
                tally['actions'] += 1
                check((e['ranks'] is not None) == (review or buy) and
                      (e['change'] is not None) == buy and (e['ns'][2] > 0) == buy,
                      'receipt or update time')
                if review or buy:
                    r = ranks(e['ranks'])
                if review:
                    tally['reviews'] += 1
                    tally['review_strict'] += int(r[0] != r[1])
                    tally['review_hits'] += int(r[act] > r[1 - act])
                if buy:
                    win, lose = np.where(r[:, None] > r)
                    tally['train_strict'] += len(win)
                    tally['paid'] += 1
                    cases.append(x[win] - x[lose])
                    candidates.append((pair, r[1] - r[0], r[act] > r[1 - act]))
                    new, h, info = fit(cases, center, base, z)
                    compare('change', (np.linalg.norm(new - w), *info), e['change'])
                    w = new
                    paths[-1].append(w)
                    compare('old_margin', c @ w, margins)
                    tally['old_margin_checks'] += len(c)
            check(board.game_over, 'incomplete game')
            tally['games'] += 1
            game += 1
            if number == 2:
                # Seal before the optional revisit. Correctness refers to the final readout.
                eligible = [(v, won) for v, sign, won in candidates if (v @ w) * sign > 0]
                for row, won in sorted(eligible, key=lambda pair: abs(pair[0] @ w)):
                    s = np.linalg.svd(np.stack(fixed + [row]), compute_uv=False)
                    if s[0] < 1.e4 * s[-1]:
                        fixed.append(row)
                        margins.append(float(row @ w))
                        tally['anchors_wrong_at_action'] += int(not won)
                    if len(fixed) - len(c) == 3:
                        break
                check(len(fixed) - len(c) == log['counts'][lesson], 'anchor count')
    check(sum(len(p) - 1 for p in paths) == log['updates'], 'total cost')
    tally['anchors'] += len(fixed)
    return paths


def exam() -> tuple:
    """Build blind inputs and a directed winner/loser list, excluding teacher ties."""
    raw, files, lock = {}, {}, None
    for path in sorted((DATA / 'berth_exams').glob('*.json')):
        files[path.name] = digest(path)
        block = json.loads(path.read_bytes())
        if lock is None:
            lock = block['inputs']
        check(lock == block['inputs'], 'mixed exam versions')
        for key, games in block['records'].items():
            check(int(key) not in raw and len(games) == 3, 'duplicate opening or missing style')
            raw[int(key)] = games
    check(sorted(raw) == list(range(150)), 'exam coverage')
    positions, history_positions = set(), set()
    points = []
    inputs = {(lag, field): np.empty((450, 16, D)) for lag in range(3) for field in range(3)}
    labels = {key: [] for key in inputs}
    for opening in range(150):
        check(len({tuple(g['history'][:8]) for g in raw[opening]}) == 1, 'opening mismatch')
        for g in raw[opening]:
            history, menu = g['history'], g['points']
            check(len(history) == TIMES[opening % 8] and len(set(menu)) == len(menu) == 16,
                  'exam depth or menu')
            b = GoBoard(10)
            for k, p in enumerate(history, 1):
                b.play(p)
                if len(history) - k in (0, 4, 8):
                    lag = (len(history) - k) // 4
                    history_positions.add(b.position_key())
                    x = features(b)
                    for field in range(3):
                        key = lag, field
                        inputs[key][len(points)] = view(x, menu, field)
                        labels[key].append(ranks(g['ranks'][lag][field]))
            check(all(p < 100 and b.is_legal(p) for p in menu), 'illegal exam menu')
            points.append(menu)
            positions.add(b.position_key())
    pairs = {}
    points = np.asarray(points)
    for key, cards in labels.items():
        r = np.stack(cards)
        row, win, lose = np.where(r[:, :, None] > r[:, None, :])
        pairs[key] = row, win, lose, points[row, win] < points[row, lose]
    return inputs, pairs, len(positions), history_positions, files, lock


def score(tasks: list, paths: list, inputs: dict, pairs: dict, tally: Counter) -> dict:
    """Recompute each paid prefix, all old lessons and the six final diagnostics."""
    paid = np.array([len(p) - 1 for p in paths])
    hits = np.zeros((9, 13, 150), dtype=int)
    old = np.zeros((9, 9, 150), dtype=int)
    den = np.zeros((9, 150), dtype=int)
    aux = np.zeros((9, 6))
    for i, (label, query, unseen) in enumerate(tasks):
        row, win, lose, smaller = pairs[label]
        den[i] = np.bincount(row // 3, minlength=150)
        check(np.all(den[i] > 0), 'undefined accuracy')

        def counts(q, weights):
            values = inputs[q] @ np.stack(weights, axis=1)
            gap = values[row, win] - values[row, lose]
            equal = abs(gap) < 1.e-12
            ok = np.where(equal, smaller[:, None], gap > 0)
            tally['near_tie_decisions'] += int(np.sum(equal))
            tally['strict_sign_discrepancies'] += int(np.sum(equal & (gap != 0) & (ok != (gap > 0))))
            return np.stack([np.bincount(row[v] // 3, minlength=150) for v in ok.T])

        states = [(paths[i][-1] + p[-1]) / 2 for p in paths[i:]]
        n = len(paths[i])
        count = counts(query, paths[i] + states)
        hits[i, :n] = count[:n]
        hits[i, n:] = count[n - 1]
        old[i:, i] = count[n:]
        check(np.array_equal(hits[i, -1], old[i, i]), 'drift before next task')
        t, j = query
        for k, q in enumerate((unseen, (0, j), ((t + 1) % 3, j), (t, (j + 1) % 3), label, query)):
            aux[i, k] = counts(q, states[-1:]).sum() / len(row)
    return dict(paid=paid, hits=hits, old=old, den=den, aux=aux)


def stages(arrays: dict, misread: np.ndarray) -> list:
    """Separate initial competence from new passes, and abstention from failed learning."""
    start, end = (5 * arrays['hits'][:, :, j].sum(-1) >= 4 * arrays['den'].sum(-1)
                  for j in (0, -1))
    paid = arrays['paid']
    check(np.all(start[paid == 0] == end[paid == 0]), 'zero-cost change')
    masks = dict(zero_pass=(paid == 0) & start, zero_fail=(paid == 0) & ~start,
                 paid_pass=(paid > 0) & start & end, paid_gain=~start & end,
                 paid_loss=start & ~end, paid_fail=(paid > 0) & ~start & ~end,
                 misread=misread, misread_fail=misread & ~end)
    return [{k: int(v[:, i:i + 3].sum()) for k, v in masks.items()} for i in (0, 3, 6)]


def audit() -> tuple:
    """Read the 18 keep logs and the blind cards without consulting the official scores."""
    text = json.loads((DATA / 'berth_text.json').read_bytes())
    lang = {k: int(np.argmax(v)) for k, v in text['scores'].items()}
    check(json.loads((DATA / 'cove_engine_query_dev.json').read_bytes())['price'] == PRICE,
          'price differs from the protocol')
    inputs, pairs, current_count, positions, exams, exam_lock = exam()
    rows, games, tally, errors, misread = [], {}, Counter(), Counter(), []
    for seed in range(37101, 37119):
        path = DATA / f'berth_games/{seed}.json'
        raw = json.loads(path.read_bytes())
        games[str(seed)] = digest(path)
        check(raw['seed'] == seed, 'wrong student')
        if not rows:
            lock = raw['inputs']
            check(exam_lock.items() <= lock.items(), 'training / exam source mismatch')
            for key, value in lock.items():
                if key not in ('engine', 'weights'):
                    check(value == digest(ROOT / key), f'source changed {key}')
        check(lock == raw['inputs'], 'mixed collection versions')
        tasks = schedule(seed, lang)
        misread.append([t != q for t, q, _ in tasks])
        paths = replay(seed, raw['arms']['keep'], tasks, tally, errors, positions)
        rows.append(score(tasks, paths, inputs, pairs, tally))
    arrays = {name: np.stack([v[name] for v in rows]) for name in rows[0]}
    cost = arrays['paid'].reshape(18, 3, 3)
    exam_strict = sum(len(v[0]) for v in pairs.values())
    report = dict(code=digest(Path(__file__)), games=games, exams=exams, ledger=dict(tally),
                  max_abs_error=dict(errors), exam_positions=current_count,
                  exam_positions_including_lags=len(positions),
                  exam_strict=exam_strict, exam_ties=450 * 9 * 120 - exam_strict,
                  stage_paid=cost.sum((0, 2)).tolist(), stage_zero=(cost == 0).sum((0, 2)).tolist(),
                  students=18, lessons=162, stage_status=stages(arrays, np.asarray(misread)))
    return report, arrays


def main() -> None:
    report, arrays = audit()
    path = DATA / 'berth_score.npz'
    report['matched_entries'] = {}
    with np.load(path, allow_pickle=False) as saved:
        for name, value in arrays.items():
            np.testing.assert_array_equal(value, saved[f'keep_{name}'])
            report['matched_entries'][name] = value.size
    report['arrays'] = digest(path)
    out = DATA / 'berth_audit.json'
    if out.exists():
        check(json.loads(out.read_bytes()) == report, 'audit mismatch')
    else:
        with out.open('x') as f:
            json.dump(report, f, indent=2, allow_nan=False)
    print(report['ledger'], report['matched_entries'])


if __name__ == '__main__':
    main()
