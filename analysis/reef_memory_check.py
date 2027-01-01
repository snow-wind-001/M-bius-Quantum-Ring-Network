"""Recount E29 memory payments and programs, construct a 96-move legal lower bound."""

from __future__ import annotations

from hashlib import sha256
import json
from math import factorial, log2

import numpy as np

from analysis.sail_summary import paired
from experiments.reef_memory import (BACKENDS, ORDER, PANEL, PER_STUDENT, RAW, SEEDS,
                                     SHAPES, curriculum, inputs, unpack)
from mqr.go import GoBoard
from mqr.studies.dune_agent import IMAGE, MUL

DEST = RAW.with_name('reef_memory_check.json')
WITNESS = (
    53, 22, 19, 4, 80, 51, 28, 52, 13, 16, 32, 21, 40, 42, 77, 46, 45, 63,
    64, 49, 26, 72, 33, 23, 54, 15, 71, 6, 60, 61, 44, 39, 18, 78, 89, 7,
    68, 25, 57, 1, 84, 85, 65, 92, 99, 27, 82, 83, 2, 35, 97, 38, 47, 14,
    30, 87, 41, 37, 88, 66, 10, 76, 91, 73, 11, 58, 56, 75, 96, 34, 69, 94,
    59, 31, 74, 12, 50, 9, 81, 95, 67, 36, 8, 17, 86, 5, 90, 93, 87, 3, 79,
    70, 90, 91, 43, 20,
)
GROUPS = {'first': [0], 'transfer': [1, 3, 6, 7], 'exception': [4],
          'new': [0, 1, 3, 4, 6, 7], 'old': [2, 5, 8]}


def certificate(history: tuple = WITNESS) -> dict:
    """Check fixed empty neighbors, permanent marker and injective menu rankings."""
    assert len(history) == 96 and len(set(history[:72])) == 72
    free = set(range(100)) - set(history[:72])
    dist = lambda a, b: (a // 10 - b // 10)**2 + (a % 10 - b % 10)**2
    assert all(min(dist(i, j) for j in free) == 1 for i in history[:72])
    assert history[72] in free
    b = GoBoard(10)
    for i, p in enumerate(history):
        move = b.play(p)
        if i < 72:
            assert not move.captures
        else:
            assert b.board[history[72]] == 1
    menu = b.legal_moves(include_pass=False)
    for p in menu:
        c = b.copy()
        c.play(p)
        assert c.board[history[72]] == 1
    counts = [len({tuple(sorted(menu, key=lambda p: (dist(u, p), p)))
                   for u in history[k:72:2]}) for k in range(2)]
    assert counts == [36, 36]
    worlds = factorial(36) ** 2
    return dict(history=history, menu=menu, distinct=counts, marker=history[72],
                worlds=str(worlds), bits=log2(worlds), ceiling=(worlds - 1).bit_length(),
                max_complete_32=2**256 / worlds)


def direct(points: np.ndarray, pairs: np.ndarray, lags: np.ndarray,
           mode: str, budget: int) -> np.ndarray:
    """Compute expected actions from the raw target address without a recurrent code."""
    if mode == 'suffix':
        cap = min(96, int((budget * 8) / log2(100)))
        active = (np.arange(100) == points[:, None]) | (lags[:, None] > cap)
    else:
        # Independently list membership by axis for the five spatial grids.
        labels = {1: '0000000000', 2: '0000011111', 3: '0001111222',
                  4: '0011122333', 10: '0123456789'}
        h, w = SHAPES[budget]
        encoding = np.array([int(labels[h][i // 10] + labels[w][i % 10])
                             for i in range(100)])
        active = encoding[points, None] == encoding[None, :]
    a, b = pairs.T.astype(int)
    p = np.arange(100)
    def dist(v):
        return 100 * ((p // 10 - v[:, None] // 10)**2 + (p % 10 - v[:, None] % 10)**2)
    result = dist(b) + b[:, None] < dist(a) + a[:, None]
    return np.stack([(result[:, img] & active).sum(1) for img in IMAGE], 1) / active.sum(1)[:, None]


def replay_controls(pr: np.ndarray, pairs: np.ndarray, y: np.ndarray, item: dict) -> int:
    """Reconstruct every update in log space. Accept any maximizer for numerical ties."""
    ties = 0
    for j, seed in enumerate(SEEDS):
        for role in ('warm', 'cold'):
            student = item['streams'][str(seed)][role]
            offset = PANEL + j * PER_STUDENT
            evidence = np.zeros(8)
            saved = {}
            for row in student['ledger']:
                key = row['frame']
                old = key in saved
                if old:
                    offset += 16
                    assert row['trace'] == [saved[key]]
                    continue
                logq = evidence - evidence.max()
                posterior = np.exp(logq) / np.exp(logq).sum()
                prior = np.log(.8 * posterior + .025) if role == 'warm' else np.zeros(8)
                ll = np.zeros(8)
                for i, g in enumerate(row['trace']):
                    w = prior + ll
                    assert w[MUL[key].index(g)] >= w.max() - 1e-8
                    ties += int(((w.max() - w) < 1e-8).sum() > 1)
                    if i < 16:
                        x = pr[offset, list(MUL[key])]
                        ll += np.log(np.clip(x if y[offset, row['target']] else 1 - x, .001, .999))
                        offset += 1
                if role == 'warm':
                    z = np.exp(ll - ll.max())
                    evidence += np.log(.8 * z + .025 * z.sum())
                saved[key] = row['trace'][-1]
            implied = np.exp(evidence - evidence.max())
            assert np.allclose(implied / implied.sum(), student['shared'], atol=1e-12, rtol=0)
    return ties


def clocks(scores: np.ndarray) -> tuple[int, int]:
    """First and sustained pass counts, 17 represents right-censored failure."""
    good = 5 * scores >= 4 * PANEL
    return (int(good.argmax()) if good.any() else 17,
            int(16 - good[::-1].argmin() + 1) if not good.all() else 0)


def inspect_student(seed: int, info: dict, labels: np.ndarray, grid: np.ndarray,
                    proposed: np.ndarray | None) -> tuple[dict, np.ndarray]:
    """Read test scores from a fixed program grid without using training accuracy."""
    stages = info['ledger']
    assert len(stages) == len(ORDER) and info['paid'] == 96
    saved, rows = {}, []
    for i, (r, expected) in enumerate(zip(stages, curriculum(seed))):
        frame, target = expected
        assert frame == r['frame'] and target == r['target']
        path = r['trace']
        previous = frame in saved
        assert len(r['acts']) == 16 and len(path) == (1 if previous else 17)
        assert previous == (i in GROUPS['old'])
        if previous:
            assert path == [saved[frame]]
        sl = slice(i * 16, (i + 1) * 16)
        if proposed is not None:
            used = [path[0]] * 16 if previous else path[:-1]
            assert np.array_equal(proposed[sl][np.arange(16), used], r['acts'])
        hit = np.equal(r['acts'], labels[sl, target])
        scores = grid[target, path]
        first, stable = (-1, -1) if previous else clocks(scores)
        rows.append([hit.mean(), scores[-1] / PANEL, path[-1] == target,
                     first, stable, hit[:4].mean(), 5 * scores[-1] >= 4 * PANEL])
        saved[frame] = path[-1]
    matrix = np.array(rows)
    stats = {}
    for name, ids in GROUPS.items():
        z = matrix[ids]
        for k, key in enumerate(('online', 'end', 'exact', 'first', 'stable', 'opening', 'passed')):
            if name == 'old' and k in (3, 4):
                continue
            stats[name + '_' + key] = z[:, k].mean()
        if name != 'old':
            for n in (0, 1, 2, 4, 8, 16):
                stats[name + '_by' + str(n)] = (z[:, 3] <= n).mean()
            stats[name + '_miss'] = (z[:, 3] == 17).sum()
            stats[name + '_unstable'] = (z[:, 4] == 17).sum()
    return stats, matrix[GROUPS['transfer'], 3]


def summarize(rows: list[dict]) -> dict:
    return {k: paired([r[k] for r in rows]) for k in rows[0]}


def comparison(lhs: list[dict], rhs: list[dict]) -> dict:
    return summarize([{k: a[k] - b[k] for k in a} for a, b in zip(lhs, rhs)])


def main() -> None:
    raw = json.loads(RAW.read_bytes())
    assert raw['inputs'] == inputs()
    bound = certificate()
    _, pairs, lags, truth, labels = unpack(raw['records'])
    assert len(set(raw['records'])) == len(raw['records']) == PANEL + PER_STUDENT * len(SEEDS)
    out = dict(witness=bound, digest=sha256(RAW.read_bytes()).hexdigest(), summary={}, delta={})
    records = {}
    for budget in SHAPES:
        assert raw['arms'][f'ring{budget}'] == raw['arms'][f'queue{budget}']
        for mode in BACKENDS:
            name = f'{mode}{budget}'
            item = raw['arms'][name]
            grid = np.array(item['grid'])
            votes = None
            ties = None
            if mode in ('ring', 'queue', 'suffix'):
                pr = direct(truth, pairs, lags, mode, budget)
                votes = (pr > .5) | ((pr == .5) & (pairs[:, 1:] < pairs[:, :1]))
                assert sha256(votes.tobytes()).hexdigest() == item['choice_digest']
                assert np.array_equal(grid, (labels[:PANEL, :, None] ==
                                              votes[:PANEL, None, :]).sum(0))
                ties = replay_controls(pr, pairs, labels, item)
            side = {'warm': [], 'cold': []}
            gains, n_match = [], 0
            for j, seed in enumerate(SEEDS):
                span = slice(PANEL + j * PER_STUDENT, PANEL + (j + 1) * PER_STUDENT)
                times = {}
                for key in side:
                    stats, t = inspect_student(seed, item['streams'][str(seed)][key], labels[span],
                                               grid, votes[span] if votes is not None else None)
                    side[key].append(stats)
                    times[key] = t
                warm, cold = times['warm'], times['cold']
                ok = (cold > 0) & (cold < 17) & (warm < 17)
                if ok.any():
                    n_match += int(ok.sum())
                    gains.append((1. - warm[ok] / cold[ok]).mean())
            records[name] = side
            out['summary'][name] = dict(
                oracle=float(np.diag(grid).mean() / PANEL), ties=ties,
                max_wrong=float((grid - PANEL * np.eye(8)).max() / PANEL),
                lag={k: [x / n, a / (n * 8)] for k, (n, x, a) in item['slices'].items()},
                point=sum(u[1] for u in item['slices'].values()) / PANEL,
                warm=summarize(side['warm']), cold=summarize(side['cold']),
                gap=comparison(side['warm'], side['cold']),
                gaining=dict(pairs=n_match, students=len(gains), g=paired(gains) if gains else None))
            if budget == 32:
                print(name, [round(out['summary'][name]['warm'][k][0], 4)
                             for k in ('transfer_online', 'transfer_first', 'transfer_passed',
                                       'exception_online', 'old_online')])
        for mode in BACKENDS[1:]:
            out['delta'][f'ring-{mode}{budget}'] = comparison(
                records[f'ring{budget}']['warm'], records[f'{mode}{budget}']['warm'])
    DEST.write_text(json.dumps(out, allow_nan=False, separators=(',', ':')) + '\n')
    print('Verified', out['digest'], 'lower bound', bound['ceiling'])


if __name__ == '__main__':
    main()

