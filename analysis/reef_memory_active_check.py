"""Audit adaptive E29 memory billing by replaying likelihoods from the raw requested point."""

from hashlib import sha256
import json

import numpy as np

from analysis.reef_memory_check import (GROUPS, MUL, comparison, direct,
                                         summarize, paired)
from experiments.reef_memory_active import ARMS, FILE, SEEDS, base, inputs

DEST = FILE.with_name('reef_memory_active_check.json')


def inspect(seed: int, role: str, student: dict, grid: np.ndarray, probs: np.ndarray,
            labels: np.ndarray, choices: np.ndarray) -> tuple[dict, np.ndarray]:
    """Recompute all fee decisions, trajectories and old behavior from demonstrations."""
    paid, offset, saved = 0, 0, {}
    stages = []
    shared = np.ones(8) / 8
    inherit = role not in ('independent', 'fixed', 'low', 'lower')
    for i, (row, task) in enumerate(zip(student['ledger'], base.curriculum(seed), strict=True)):
        frame, target = task
        assert frame == row['frame'] and target == row['target']
        old = frame in saved
        assert old == (i in GROUPS['old'])
        likelihood = np.ones(8)
        prior = .8 * shared + .025 if inherit else np.full(8, .125)
        weak = shared / 8 + .875 / 8 if role in ('split', 'queue', 'single', 'single_queue') else prior
        path = row['trace']
        cost, hits = 0, []
        for a, buy in zip(row['acts'], row['buys'], strict=True):
            g = path[cost]
            assert choices[offset, g] == a
            hits.append(int(labels[offset, target] == a))
            p = probs[offset]
            if old:
                assert saved[frame] == g and buy == 0
            else:
                k = MUL[frame].index(g)
                w = weak * likelihood
                assert w[k] >= w.max() * (1. - 1e-9)
                post = prior * likelihood
                stop = (cost >= 2 and post[k] / post.sum() >= .99
                        and likelihood[k] / likelihood.sum() >= .95)
                if role in ('single', 'low', 'lower', 'single_queue'):
                    score = (.25 * shared + .75 / 8) * likelihood
                    stop = cost >= 2 and score[k] / score.sum() >= (.90 if role == 'lower' else .95)
                assert buy == (role == 'fixed' or (not stop and p.max() > p.min()))
                if buy:
                    z = p[list(MUL[frame])]
                    likelihood *= np.clip(z if labels[offset, target] else 1. - z, .001, .999)
                    cost += 1
            offset += 1
        assert len(hits) == 16 and len(path) == cost + 1
        if not old:
            w = weak * likelihood
            assert w[MUL[frame].index(path[-1])] >= w.max() * (1. - 1e-9)
            saved[frame] = path[-1]
            if inherit:
                shared *= .8 * likelihood + .025 * likelihood.sum()
                shared /= shared.sum()
        paid += cost
        scores = grid[target, path]
        if old:
            first, stable = -1, -1
        else:
            ok = (5 * scores >= 4 * base.PANEL)
            first = int(ok.argmax()) if ok.any() else 17
            stable = (int(np.flatnonzero(~ok)[-1]) + 1 if not ok.all() else 0) if ok[-1] else 17
        stages.append([cost, np.mean(hits), scores[-1] / base.PANEL,
                       5 * scores[-1] >= 4 * base.PANEL, first, stable])
    assert offset == base.PER_STUDENT and paid == student['paid']
    assert np.max(np.abs(shared - student['shared'])) < 1e-10
    summary = {'paid': paid}
    data = np.array(stages)
    for name, ids in GROUPS.items():
        z = data[ids]
        for j, key in enumerate(('cost', 'online', 'end', 'passed', 'first', 'stable')):
            if j < 4 or name != 'old':
                summary[f'{name}_{key}'] = z[:, j].mean()
        if name != 'old':
            summary[f'{name}_miss'] = (z[:, 4] == 17).sum()
            summary[f'{name}_unstable'] = (z[:, 5] == 17).sum()
            for n in (0, 1, 2, 4, 8, 16):
                summary[f'{name}_by{n}'] = (z[:, 4] <= n).mean()
    return summary, data[GROUPS['transfer'], 4]


def main() -> None:
    raw = json.loads(FILE.read_bytes())
    assert raw['inputs'] == inputs()
    assert not set(raw['records']).intersection(json.loads(base.RAW.read_bytes())['records'])
    _, pairs, lags, truth, labels = base.unpack(raw['records'])
    probs = direct(truth, pairs, lags, 'ring', 32)
    choices = (probs > .5) | ((probs == .5) & (pairs[:, 1:] < pairs[:, :1]))
    n = base.PANEL
    grid = (labels[:n, :, None] == choices[:n, None, :]).sum(0)
    assert np.array_equal(grid, raw['grid'])
    rows = {role: [] for role in ARMS}
    gains, valid, billed = [], 0, []
    per_student = {}
    for j, seed in enumerate(SEEDS):
        sl = slice(n + j * base.PER_STUDENT, n + (j + 1) * base.PER_STUDENT)
        stream = raw['streams'][str(seed)]
        assert stream['split'] == stream['queue']
        start = {}
        for role in ARMS:
            result, start[role] = inspect(seed, role, stream[role], grid, probs[sl],
                                          labels[sl], choices[sl])
            rows[role].append(result)
        per_student[str(seed)] = {role: stream[role]['paid'] for role in ARMS}
        billed.append(stream['split']['paid'] - stream['independent']['paid'])
        a, b = start['split'], start['independent']
        both = (b > 0) & (b < 17) & (a < 17)
        if both.any():
            valid += int(both.sum())
            gains.append(np.mean(1 - a[both] / b[both]))
    differences = {k: comparison(rows['split'], v) for k, v in rows.items() if k != 'split'}
    gates = {}
    for k, d in differences.items():
        gates[k] = dict(cost=bool(d['paid'][2] < 0), exception=bool(d['exception_online'][1] >= -.03),
                        **{name: bool(d[name][1] >= -.02) for name in
                           ('new_online', 'new_passed', 'old_online', 'old_passed')})
    out = dict(digest=sha256(FILE.read_bytes()).hexdigest(),
               means={k: summarize(v) for k, v in rows.items()}, delta=differences,
               gates=gates, per_student=per_student, cheaper=int((np.array(billed) < 0).sum()),
               equal=billed.count(0), gaining=dict(pairs=valid, students=len(gains),
                                                   g=paired(gains) if gains else None))
    DEST.write_text(json.dumps(out, allow_nan=False, separators=(',', ':')) + '\n')
    print(gates, out['means']['split']['paid'], differences['independent']['paid'])


if __name__ == '__main__':
    main()

