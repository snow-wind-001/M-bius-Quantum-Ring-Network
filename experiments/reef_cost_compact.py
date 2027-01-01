"""E29 verification cohort after the empirical route-reliability failure."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from experiments import reef_cost as trial
from mqr.studies.reef_cost_compact import Compact, FIXED

protocol = trial.protocol
SEEDS = range(29701, 29733)
WORLD = 'dispersed'
PAPER = 2974000
ARMS = ('compact', 'late_compact', 'budget', 'frozen', 'patient', 'urgent', 'static', 'half',
        'early', 'vote', 'separate', 'flat', 'compact_queue', 'compact_table')
FILE = protocol.base.OUT/'reef_cost_compact.json'
PLAN = trial.ROOT/'analysis/reef_cost_compact_plan.md'


def inputs() -> dict:
    paths = (Path(__file__), PLAN, trial.ROOT/'mqr/studies/reef_cost_compact.py')
    return dict(trial.inputs(), **{
        str(p.resolve().relative_to(trial.ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths})


def run(job: tuple) -> tuple:
    name = job[-1].removeprefix('late_')
    if not name.startswith('compact') and name not in FIXED:
        return trial.run(job)
    obj = Compact(name)
    with patch.object(trial, 'student', lambda _: obj):
        seed, arm, row = trial.run(job)
    for item, status in zip(row['ledger'], obj.trace, strict=True):
        item['controller'] = list(status)
        if status[3] is not None:
            assert status[3] == 32-item['hits']
    return seed, arm, row


def main() -> None:
    old = json.loads(FILE.read_bytes()) if FILE.exists() else None
    h = inputs()
    grid = protocol.base.paper(PAPER)
    protocol.base.rotated()
    start = perf_counter()
    pre = trial.tables()
    elapsed = perf_counter() - start
    print('precompute (E29 controls)', elapsed, flush=True)
    rows = {seed: {} for seed in SEEDS}
    if old:
        assert old['inputs'] == h and old['geometry'] == pre and old['scores'] == grid.tolist()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, arm, result in pool.map(run, [(s, WORLD, a) for s in SEEDS for a in ARMS]):
            row = rows[seed]
            row[arm] = result
            if old:
                other = old['rows'][str(seed)][arm]
                assert other.keys() == result.keys()
                assert all(other[k] == v for k, v in result.items() if k != 'time')
            if arm == ARMS[-1]:
                assert row['compact']['digest'] == row['compact_table']['digest'] == row['compact_queue']['digest']
                print(seed, flush=True)
    assert inputs() == h
    if old:
        print('complete replay')
    else:
        FILE.write_text(json.dumps(dict(inputs=h, scores=grid.tolist(), geometry=pre,
                                        precompute_seconds=elapsed, rows=rows),
                                   separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
