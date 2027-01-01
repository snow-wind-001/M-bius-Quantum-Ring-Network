"""Held-out counterfactual exams. Pair dependence is all-or-nothing for true bijections."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.tidal_study import FILE, SEEDS, lock, schedule
from mqr.studies.tidal_words import TRAIN, BLIND, INDEX, OUT, apply_op


def prompts(pool: tuple, depth: int, paired: bool, seed: int) -> tuple:
    r = np.random.default_rng(seed)
    ops = r.integers(0, 2 if paired else 4, (256, depth))
    idx = np.array([[INDEX[s] for s in row] for row in pool])
    seq = idx[ops, r.integers(idx.shape[1], size=ops.shape)]
    start = np.tile(np.arange(2), (256, 1)) if paired else r.integers(0, 2, (256, 1))
    end = start.copy()
    for op in ops.T:
        end = np.where(op[:, None]<2, end ^ op[:, None], op[:, None]-2)
    return start, seq, end


def exam(table: np.ndarray, query: tuple, reset: bool = False) -> tuple:
    """table has shape [students,phrases,2]. Both initial states get the same held-out text."""
    first, seq, end = query
    state = first[None, :, :]
    for key in seq.T:
        state = table[np.arange(len(table))[:, None, None], key[None, :, None],
                      first[None, :, :] if reset else state]
    hits = state == end[None, :, :]
    return hits.all(2).mean(1), hits.mean((1, 2))


def interval(x: np.ndarray) -> list:
    rng = np.random.default_rng(300211)
    means = x[rng.integers(len(x), size=(10000, len(x)))].mean(1)
    return [float(x.mean()), *np.quantile(means, [.025, .975]).tolist()]


def assess(tables: np.ndarray, reset: bool = False) -> dict:
    metrics = {}
    for depth in (1, 2, 8, 32):
        metrics[f'n{depth}'] = exam(tables, prompts(BLIND, depth, False, 30020+depth), reset)[0]
        q = prompts(BLIND, depth, True, 30120+depth)
        metrics[f'p{depth}'], metrics[f'i{depth}'] = exam(tables, q, reset)
        if depth == 32:
            a, z, b = q
            old = prompts(TRAIN, depth, True, 30120+depth)
            assert np.array_equal(old[2], b)
            mixed = old[1].copy()
            mixed[:, [0, -1]] = z[:, [0, -1]]
            metrics['mixed'] = exam(tables, (a, mixed, b), reset)[0]
            metrics['trained'] = exam(tables, old, reset)[0]
    metrics['primary'] = .5*(metrics['p8']+metrics['p32'])
    metrics['normal'] = np.mean([metrics[f'n{k}'] for k in (1, 2, 8, 32)], 0)
    for op, g in enumerate(BLIND):
        ok = tables[:, [INDEX[t] for t in g]] == [apply_op(i, op) for i in (0, 1)]
        metrics[f'op{op}'] = ok.all(2).mean(1)
        metrics[f'hit{op}'] = ok.mean((1, 2))
    metrics['single'] = np.mean([metrics['hit'+str(i)] for i in range(4)], 0)
    return metrics


def main() -> None:
    data = json.loads(FILE.read_bytes())
    assert lock() == data['inputs']
    stats, summaries, gaps, logs = {}, {}, {}, {}
    for arm, runs in data['arms'].items():
        assert [row['seed'] for row in runs] == list(SEEDS)
        history = np.array([[r['table'] for r in row['stages']] for row in runs])
        scores = assess(history[:, -1], arm == 'reset')
        blind = []
        for t in range(history.shape[1]):
            hits = [(history[:, t, [INDEX[w] for w in g]] ==
                     [apply_op(i, op) for i in (0, 1)]).mean((1, 2)) for op, g in enumerate(BLIND)]
            blind.append(np.mean(hits, 0))
        blind = np.stack(blind, 1)
        scores['worst_blind'] = blind[:, 0]-blind.min(1)
        action = np.array([[[v[4] for v in g['issued']] for g in row['stages']] for row in runs])
        scores['online'] = action.mean((1, 2))
        scores['later'] = action[:, 1:].mean((1, 2))
        logs[arm] = dict(actions=action.mean((0, 2)).tolist(), blind=blind.mean(0).tolist(),
                         attempts=sum(sum(g['trials']) for r in runs for g in r['stages']),
                         timing=np.mean([r['seconds'] for r in runs], 0).tolist())
        steps = [g['log'] for r in runs for g in r['stages']]
        logs[arm].update(max_drift=max(s['drift'] for s in steps),
                         step=np.mean([s['step'] for s in steps]), nonzero=sum(s['step']>1.e-9 for s in steps),
                         total=sum(s['new'] for s in steps), final=sum(r['stages'][-1]['log']['seen'] for r in runs))
        stats[arm] = scores
        if arm == 'inject':
            stats['mute'] = assess(np.array([r['cut'] for r in runs]))
    for k, v in stats.items():
        summaries[k] = {key: interval(z) for key, z in v.items()}
        if k != 'inject':
            gaps[k] = {key: interval(stats['inject'][key]-z) for key, z in v.items()}
        print(k, {x: round(100*row[0], 2) for x, row in summaries[k].items() if x in
                  ('single', 'normal', 'primary', 'p8', 'p32', 'mixed', 'trained', 'later', 'worst_blind')})
    print('diff', {k: gaps[k]['primary'] for k in gaps}, logs['inject'])
    result = dict(summary=summaries, paired=gaps, log=logs,
                  raw={k: {m: s.tolist() for m, s in x.items()} for k, x in stats.items()},
                  scoring=sha256(Path(__file__).read_bytes()).hexdigest(), data=sha256(FILE.read_bytes()).hexdigest())
    file = OUT/'tidal_score.json'
    if file.exists():
        assert result == json.loads(file.read_bytes())
    else:
        file.write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
