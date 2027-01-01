"""Online E31 students. Only the examiner accesses hidden targets or the final panel."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.arc_growth_games import PANEL, RAW, ROOT, SEEDS, digest, load, stream, symbols
from mqr.studies.arc_growth import Bank, Config, Filter, Ring, digital

CONFIG = {
    'growth': Config(), 'no_prior': Config(fast=False),
    'pool': Config(search='full'), 'dense': Config(search='full', dense=True),
    'one': Config(search='one'), 'oblique': Config(mode='oblique'),
    'clean': Config(mode='spin_clean'), 'tilted': Config(mode='oblique_clean'),
    'queue': Config(mode='bits', search='full')
}
RESULT = RAW.with_name('arc_growth.json')
FIELDS = ('before', 'after', 'owned', 'trial', 'paid', 'actions', 'hits', 'histories',
          'shadow', 'created', 'peak', 'max_candidates', 'initial_test', 'final_test')
TEST = ('bands', 'quick', 'fit', 'validation', 'selected')


def inputs(seed: int, records: dict) -> tuple:
    data = stream(seed)
    assert digest(data) == records['data'][str(seed)]
    games, q, programs, target, eps = data
    return symbols(games[:, :72].astype(int)), q, programs, target, eps


def panel_scores(data: tuple, mode: str) -> np.ndarray:
    """All [prediction program,true program] exam counts from never-purchased games."""
    x, q, _, truth, noise = data
    if mode == 'bits':
        response = digital(x)
    else:
        filt = Filter(mode)
        response = np.stack([Ring(k).run(filt, x, noise) for k in range(3)], axis=1)
    answers = np.take_along_axis(response, (q[:, None, None]+np.arange(24)) % 24, 2)
    ans = answers.reshape(-1, 72)
    return np.count_nonzero(ans[:, :, None] == truth[:, None, :], axis=0)


def lesson(student: Bank, x: np.ndarray, q: np.ndarray, truth: np.ndarray,
           eps: np.ndarray) -> tuple:
    """Batch only past-independent encoding inside a fixed schedule of commitments."""
    start = perf_counter()
    initial = student.program
    audit, actions = [], np.zeros(64, dtype=bool)
    paid = 0
    for bands in student.start():
        trial = student.trial(bands)
        begin = paid
        for end in (8, 16, 32):
            j = begin + end
            observations = student.read(bands, x[paid:j], eps[paid:j])
            for current in observations:
                act = trial.offer(current, q[paid])
                actions[paid] = act
                trial.settle(bool(act == truth[paid]))
                paid += 1
            if trial.closed:
                break
        audit.append([trial.log()[name] for name in TEST])
        if trial.chosen is not None:
            break
    student.finish(trial)
    training = perf_counter() - start
    start = perf_counter()
    if paid < 64:
        band, offset = divmod(student.program, 24)
        rest = student.read([band], x[paid:], eps[paid:])[:, 0]
        actions[paid:] = rest[np.arange(len(rest)), (q[paid:] + offset) % 24]
    inference = perf_counter() - start
    record = [initial, student.program, sorted(student.owned), audit, paid,
              np.packbits(actions).tobytes().hex(), int(np.sum(actions == truth)),
              student.histories, student.shadow, student.created, student.peak,
              student.max_candidates]
    return record, np.array([training, inference, paid, 64-paid])


def cohort(data: tuple, config: Config, table: np.ndarray) -> tuple:
    x, q, programs, truth, eps = data
    rows, clock = [], np.zeros(4)
    learner = Bank(config)
    for j, program in enumerate(programs):
        idx = slice(64*j, 64*(j+1))
        record, times = lesson(learner, x[idx], q[idx], truth[idx], eps[idx])
        clock += times
        checks = [-1, -1] if program < 0 else table[record[:2], program].tolist()
        rows.append(record + checks)
        # Recheck every archived course on the same unseen panel and noise realization.
        for k, route in enumerate(learner.archive):
            assert route == rows[k][1] and route // 24 in learner.owned
            if programs[k] >= 0:
                assert table[route, programs[k]] == rows[k][-1]
    return rows, clock


def sources() -> dict:
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__).resolve(), ROOT / 'mqr/studies/arc_growth.py', RAW)}


def main() -> None:
    records = load()
    panel = inputs(PANEL, records)
    tables = {mode: panel_scores(panel, mode) for mode in sorted({v.mode for v in CONFIG.values()})}
    students = {}
    times = {name: np.zeros(4) for name in CONFIG}
    start = perf_counter()
    for seed in SEEDS:
        data = inputs(seed, records)
        courses = {}
        for name, config in CONFIG.items():
            courses[name], clock = cohort(data, config, tables[config.mode])
            times[name] += clock
        students[str(seed)] = dict(program=data[2].tolist(), paths=courses)
        if seed % 10 == 0:
            print(seed, round(perf_counter()-start, 2), flush=True)
    result = dict(sources=sources(), config={k: asdict(v) for k, v in CONFIG.items()},
                  fields=list(FIELDS), test=list(TEST), students=students,
                  held={k: np.diag(v).tolist() for k, v in tables.items()})
    if RESULT.exists():
        old = json.loads(RESULT.read_bytes())
        old.pop('clock')
        assert old == result
    else:
        with RESULT.open('x') as f:
            json.dump(dict(result, clock={k: v.tolist() for k, v in times.items()}), f,
                      separators=(',', ':'))
    print('Finished paired cohorts', perf_counter()-start)


if __name__ == '__main__':
    main()
