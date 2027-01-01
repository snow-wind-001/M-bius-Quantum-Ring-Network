"""E41 independent board and pointwise audit. Reads no CNN or scoring implementation."""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random

import numpy as np

from analysis.inlet40_audit import menu
from analysis.sound39_choice_audit import features
from mqr.go import GoBoard

SCORE = Path(__file__).resolve().parent / 'results' / 'strait41_score.npz'
SPLITS = dict(train=(*range(1680, 1800), *range(2400, 3360)),
              dev=range(1920, 2040), exam=range(3600, 3720))
TIMES = (16, 20, 24, 28, 32, 36, 40, 48)
L, R = np.array(list(combinations(range(16), 2))).T
GRID = np.arange(100).reshape(10, 10)
D4 = np.stack([a[::dx, ::dy].ravel() for a in (GRID, GRID.T)
               for dx in (-1, 1) for dy in (-1, 1)])


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def canonical(board: GoBoard) -> bytes:
    """Preserve stone colors when identifying all rotations and reflections."""
    return min(x.tobytes() for x in np.asarray(board.board, dtype=np.int8)[D4])


def heuristic(b: GoBoard, visits: list) -> int:
    """Score legal non-eye continuations using capture, liberty and contact counts."""
    scores = []
    for p in range(100):
        if visits[p] >= 2 or b.board[p]:
            continue
        try:
            layout, captured, libs = b._simulate_stone(p)
        except ValueError:
            continue
        if (tuple(layout), -b.to_play) in b.position_history:
            continue
        adj = [b.board[i] for i in b._neighbors(p)]
        if captured or (libs > 1 and set(adj) != {b.to_play}):
            scores.append((400*captured + 4*min(libs, 5) + adj.count(-b.to_play), -p))
    return -max(scores)[1]


def replay(rows: list, indices: tuple | range, prior: bool = False) -> tuple:
    """Validate three continuations and every labeled board per numbered opening."""
    check(len(rows) == 3 * len(indices), 'incomplete split')
    positions, starts = set(), set()
    fields = []
    for j, row in enumerate(rows):
        index, style = indices[j // 3], j % 3
        history = row['history']
        check(len(history) == TIMES[index % 8], 'incorrect depth')
        opening = random.Random(330000000 + 100 * (16000000+index))
        rng = random.Random(600000000 + 3*index + style)
        b = GoBoard(10)
        visits = [0] * 100
        maps = []
        for t, move in enumerate(history):
            check(type(move) is int and 0 <= move < 100, 'unexpected move')
            if t < 8:
                check(move == menu(b, opening, 1)[0], 'opening mismatch')
            elif style == 0:
                check(move == menu(b, rng, 1)[0], 'random continuation')
            elif style == 1:
                check(move == heuristic(b, visits), 'heuristic continuation')
                visits[move] += 1
            elif style == 2:
                h = history[t-1]
                choices = menu(b, rng, 12)
                check(move == min(choices, key=lambda p: (p%10-h%10)**2 + (p//10-h//10)**2),
                      'local continuation')
            b.play(move)
            if t == 7:
                starts.add(canonical(b))
            if len(history)-t-1 in (0, 4, 8):
                check(b.to_play == 1, 'unexpected player')
                positions.add(canonical(b))
                if prior:
                    maps.append(features(b, list(range(100)), 0)[:, 2:].mean(1)/.9)
        if prior:
            fields.append(maps[::-1])
        check(row['points'] == menu(b, rng, 16), 'menu mismatch')
        raw = np.asarray(row['ownership'])
        check(raw.shape == (3, 100) and raw.dtype.kind == 'i'
              and raw.min() >= -1000000 and raw.max() <= 1000000, 'teacher scale')
    check(len(starts) == len(indices), 'duplicate start under board symmetry')
    return starts, positions, np.asarray(fields)


def isolation(partitions: dict) -> dict:
    """Reject shared first-eight boards and shared labeled positions across splits."""
    counts = {}
    for a, b in combinations(partitions, 2):
        left, right = partitions[a], partitions[b]
        check(not (left[0] | left[1]).intersection(right[0] | right[1]), 'overlapping splits')
    for part, (first, boards) in partitions.items():
        counts[part] = dict(openings=len(first), distinct_labeled_boards=len(boards))
    return counts


def operators() -> np.ndarray:
    """Twelve times the normalized point, axial and diagonal means, including edges."""
    ops = np.zeros((3, 100, 100), dtype=np.int64)
    for p in range(100):
        r, c = divmod(p, 10)
        for area in range(3):
            points = [10*u+v for u in range(max(0, r-1), min(10, r+2))
                      for v in range(max(0, c-1), min(10, c+2))
                      if abs(r-u) + abs(c-v) == area]
            ops[area, p, points] = 12 // len(points)
    return ops


OPS = operators()


def decisions(maps: np.ndarray, points: np.ndarray, teacher: bool) -> tuple:
    """Turn [boards,3,100] fields into [9,boards,120] preferences and gap magnitudes."""
    check(maps.shape == (len(points), 3, 100) and points.shape == (len(points), 16),
          'score shape')
    check(maps.dtype.kind == ('i' if teacher else 'f') and np.isfinite(maps).all(),
          'score type or nonfinite')
    x = maps.astype(np.int64 if teacher else np.float64)
    # Moving from present to historical comparison cancels offsets common to both times.
    x[:, 1:] = x[:, :1] - x[:, 1:]
    viewed = np.einsum('btp,sqp->tsbq', x, OPS).reshape(9, len(x), 100)
    selected = viewed[:, np.arange(len(x))[:, None], points]
    gap = selected[:, :, R] - selected[:, :, L]
    tie = np.abs(gap) <= (0 if teacher else 12.e-12)
    later = np.where(tie, points[:, R] < points[:, L], gap > 0)
    return later, np.abs(gap), tie


def measures(hits: np.ndarray, base: np.ndarray, gaps: np.ndarray, expected: np.ndarray) -> dict:
    """Match each opening count, then partition paired gains by exact teacher gaps."""
    check(hits.shape == base.shape == gaps.shape and hits.shape[0] == 9
          and hits.shape[1] % 3 == 0 and hits.shape[2] == 120, 'case shape')
    grouped = hits.reshape(9, -1, 360).sum(-1)
    check(expected.dtype.kind in 'iu' and np.array_equal(expected, grouped),
          'per-opening counts')
    totals = grouped.sum(1)
    n = hits.shape[1] * 120
    out = dict(correct=totals.tolist(), passed=(5*totals >= 4*n).tolist())
    n_openings = grouped.shape[1]
    rng = np.random.default_rng(410928)
    draws = rng.multinomial(n_openings, np.full(n_openings, 1./n_openings), 2500)
    change = grouped[3:].sum(0)
    out['change_interval'] = np.percentile(draws @ change / (n*6), [2.5, 97.5]).tolist()
    out['meets_gate'] = all(out['passed'][3:]) and out['change_interval'][0] >= .8
    for group, part in [('level', slice(0, 3)), ('change', slice(3, 9))]:
        current, old, gap = hits[part], base[part], gaps[part]
        bins = dict(all=np.ones_like(gap, dtype=bool), small=gap < 600000,
                    medium=(gap >= 600000) & (gap < 2400000), large=gap >= 2400000)
        rows = {}
        for name, keep in bins.items():
            size = int(keep.sum())
            count = int((current & keep).sum())
            gain = int((current & ~old & keep).sum())
            lost = int((old & ~current & keep).sum())
            former = int((old & keep).sum())
            check(count == former + gain - lost, 'unbalanced paired counts')
            rows[name] = dict(n=size, correct=count, prior=former, fixed=gain, spoiled=lost,
                              rate=count/size if size else None)
        rows['styles'] = [float(current[:, i::3].mean()) for i in range(3)]
        out[group] = rows
    return out


def compare(hits: dict) -> tuple:
    """Calculate paired differences of complete-opening totals before resampling."""
    full = hits['full'][3:]
    draws = np.random.default_rng(410928).multinomial(120, np.full(120, 1./120), 2500)
    contrasts = {}
    for name in ('prior', 'static', 'cut', 'now'):
        other = hits[name][3:]
        fixed, spoiled = full & ~other, ~full & other
        delta = fixed.reshape(6, 120, 360).sum((0, 2)) - spoiled.reshape(6, 120, 360).sum((0, 2))
        limits = np.percentile(draws @ delta / full.size, [2.5, 97.5]).tolist()
        contrasts[name] = dict(corrected=int(fixed.sum()), worsened=int(spoiled.sum()),
                               full_minus=[float(delta.sum()/full.size), *limits])
    return contrasts, contrasts['static']['full_minus'][1] > 0.


def audit(path: Path = SCORE) -> dict:
    """Load sealed partitions and compare the independent ledger with the saved counts."""
    from experiments.strait41_data import load, PATH

    report = json.loads(path.with_suffix('.json').read_bytes())
    digest = sha256(path.read_bytes()).hexdigest()
    check(report['arrays'] == digest, 'changed arrays')
    for source in [path.with_name('strait41_fit.json'), path.parent.parent/'strait41_score.py',
                   *(PATH/f'{s}.json' for s in (3600, 3640, 3680))]:
        check(report['sources'][source.name] == sha256(source.read_bytes()).hexdigest(),
              'changed input: ' + source.name)
    partitions = {}
    for key in ('train', 'dev'):
        partitions[key] = replay(load(key), SPLITS[key])[:2]
    rows = load('exam')
    starts, boards, prior = replay(rows, SPLITS['exam'], prior=True)
    partitions['exam'] = starts, boards
    counts = isolation(partitions)
    points = np.array([item['points'] for item in rows])
    truth, gaps, ties = decisions(np.array([item['ownership'] for item in rows]), points, True)
    check(int(ties.sum()) == report['ties'], 'teacher tie count')
    methods, hits = {}, {}
    with np.load(path, allow_pickle=False) as data:
        names = sorted(s[:-7] for s in data.files if s.endswith('_scores'))
        check({'prior', 'full', 'static', 'cut', 'now'} <= set(names)
              == {s[:-8] for s in data.files if s.endswith('_correct')}
              == set(report['scores']['change']),
              'scores and counts must be paired')
        np.testing.assert_allclose(data['prior_scores'], prior, rtol=0., atol=1.e-7)
        for key in ('full', 'static', 'cut'):
            mean = (data[key+'_4101_scores'] + data[key+'_4102_scores']) / 2
            np.testing.assert_array_equal(data[key+'_scores'], mean)
        np.testing.assert_array_equal(data['now_scores'][:, 0], data['full_scores'][:, 0])
        check(np.count_nonzero(data['now_scores'][:, 1:]) == 0, 'now must omit earlier scores')
        base = decisions(data['prior_scores'], points, False)[0] == truth
        for name in names:
            decision, _, tie = decisions(data[name + '_scores'], points, False)
            hits[name] = decision == truth
            item = measures(hits[name], base, gaps, data[name + '_correct'])
            published = report['scores']['change'][name]
            np.testing.assert_allclose([item['change']['all']['rate'], *item['change_interval']],
                                       published['accuracy'], atol=1.e-12, rtol=0.)
            check(sum(item['passed'][3:]) == published['passed'], 'change pass count')
            item['prediction_ties'] = int(tie.sum())
            methods[name] = item
    contrasts, history = compare(hits)
    for name, stats in contrasts.items():
        np.testing.assert_allclose(stats['full_minus'], report['scores']['change'][name]['full_minus'],
                                   atol=1.e-12, rtol=0.)
    gates = dict(full=methods['full']['meets_gate'], static=methods['static']['meets_gate'],
                 history=history)
    check(gates == report['gates'], 'acceptance gates')
    return dict(score_sha256=digest, splits=counts, gates=gates, full_vs=contrasts,
                teacher_ties=int(ties.sum()), comparisons=int(truth.size), methods=methods)


if __name__ == '__main__':
    print(json.dumps(audit(), indent=1, allow_nan=False))
