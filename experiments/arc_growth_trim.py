"""Prune shadow evaluation while keeping the option to refuse all structures."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.arc_growth import (
    FIELDS, Bank, CONFIG, Config, cohort, lesson, panel_scores, sources, symbols,
)
from experiments.arc_growth_trim_games import DEST, PANEL, SEEDS, digest, get, read

RESULT = DEST.with_name('arc_growth_trim.json')
POLICIES = {'growth': CONFIG['growth'], 'pool': CONFIG['pool'],
            'trim': Config(), 'reserve': Config(search='full')}


def inputs(seed: int, records: dict) -> tuple:
    data = get(seed)
    assert digest(data) == records['data'][str(seed)]
    x, q, programs, truth, eps = data
    return symbols(x[:, :72].astype(int)), q, programs, truth, eps


def prune(learner: Bank, x: np.ndarray, q: np.ndarray, truth: np.ndarray,
          eps: np.ndarray) -> tuple:
    """Use 8 common fit labels, then continue fitting contenders, then verify only one."""
    start = perf_counter()
    initial = learner.program
    learner.start()
    seen = {p // 24 for p in learner.archive} | {0}
    order = sorted(range(3), key=lambda i: (i != initial // 24, i not in seen, i))
    trial = learner.trial(order)
    audits = []
    actions = np.zeros(64, dtype=bool)
    paid = 0
    for end in (8, 16, 32):
        observations = learner.read(trial.bands, x[paid:end], eps[paid:end])
        for current in observations:
            action = trial.offer(current, q[paid])
            actions[paid] = action
            trial.settle(bool(action == truth[paid]))
            paid += 1
        audits.append([trial.bands, trial.quick, trial.hits.max(axis=1).tolist(),
                       trial.valid.tolist(), trial.chosen])
        if trial.closed:
            break
        if end == 8:
            keep = np.flatnonzero(trial.hits.max(axis=1) >= int(trial.hits.max()) - 1)
        else:
            keep = np.array([trial.best])
            trial.fitted = trial.fitted[keep]
            trial.best = 0
        trial.bands = [trial.bands[j] for j in keep]
        trial.hits = trial.hits[keep]
        trial.valid = trial.valid[keep]
    learner.finish(trial)
    training = perf_counter()-start
    start = perf_counter()
    band, offset = divmod(learner.program, 24)
    z = learner.read([band], x[paid:], eps[paid:])[:, 0]
    actions[paid:] = z[np.arange(len(z)), (q[paid:] + offset) % 24]
    inference = perf_counter()-start
    record = [initial, learner.program, sorted(learner.owned), audits, paid,
              np.packbits(actions).tobytes().hex(), int(np.sum(actions == truth)),
              learner.histories, learner.shadow, learner.created, learner.peak, learner.max_candidates]
    return record, np.array([training, inference, paid, 64-paid])


def student(data: tuple, policy: str, table: np.ndarray) -> tuple:
    cfg = POLICIES[policy]
    if policy in ('growth', 'pool'):
        return cohort(data, cfg, table)
    bank = Bank(cfg)
    x, q, programs, y, noise = data
    rows, clock = [], np.zeros(4)
    for i, p in enumerate(programs):
        ix = slice(64*i, 64*i+64)
        row, t = prune(bank, x[ix], q[ix], y[ix], noise[ix])
        scores = [-1, -1] if p < 0 else table[row[:2], p].tolist()
        rows.append(row + scores)
        clock += t
        for j, route in enumerate(bank.archive):
            assert route == rows[j][1] and route // 24 in bank.owned
            if programs[j] >= 0:
                assert table[route, programs[j]] == rows[j][-1]
    return rows, clock


def hashes() -> dict:
    return {**sources(), **{p.name: sha256(p.read_bytes()).hexdigest()
                            for p in (DEST, Path(__file__))}}


def main() -> None:
    records = read()
    table = panel_scores(inputs(PANEL, records), 'spin')
    students, times = {}, {k: np.zeros(4) for k in POLICIES}
    start = perf_counter()
    for seed in SEEDS:
        data = inputs(seed, records)
        courses = {}
        for policy in POLICIES:
            courses[policy], t = student(data, policy, table)
            times[policy] += t
        for a, b in zip(courses['trim'], courses['reserve']):
            assert all(a[k] == b[k] for k in [0, 1, 3, 4, 5, 6, 7, 10, 11, 12, 13])
        students[str(seed)] = dict(program=data[2].tolist(), paths=courses)
    result = dict(sources=hashes(), students=students, fields=list(FIELDS),
                  stages=['bands', 'quick', 'max_train', 'validation', 'selected'],
                  held=np.diag(table).tolist())
    if RESULT.exists():
        old = json.loads(RESULT.read_bytes())
        old.pop('clock')
        assert old == result
    else:
        with RESULT.open('x') as f:
            json.dump(dict(result, clock={k: v.tolist() for k, v in times.items()}), f,
                      separators=(',', ':'))
    print('Finished second cohort', perf_counter()-start)


if __name__ == '__main__':
    main()
