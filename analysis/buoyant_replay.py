"""Replay all three E27 cohorts with cached language outputs, without updating files."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments import buoyant_followup, buoyant_guard, buoyant_study
from experiments.buoyant_study import ROOT, OUT, PROGRAMS


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read(name: str) -> dict:
    return json.loads((OUT/f'buoyant_{name}.json').read_bytes())


def verify_room(check_engine: bool = False) -> None:
    """Original action trace and all receipts, never ask the engine on replay."""
    from experiments import buoyant_room as room
    raw = read('room')
    for path, code in raw['inputs'].items():
        assert digest(ROOT/path) == code, path
    if check_engine:
        assert [digest(p) for p in room.discover_sayuri_paths()] == raw['engine']
    for arm, x in raw['arms'].items():
        v = room.run(arm, x['data'])
        assert json.loads(json.dumps(v)) == x['data']
        assert room.grade(v) == x['grades']


def verify(name: str, module, workers: int = 6) -> int:
    raw, report = read(name), read(name+'_check')
    assert raw['inputs'] == module.inputs()
    h = digest(OUT/f'buoyant_{name}.json')
    assert h == report.get('checksum', report.get('sha256'))
    if name == 'guard':
        assert read('cost')['audit_sha256'] == digest(OUT/'buoyant_guard_check.json')
        assert read('cost')['sha256'] == read('mix')['source'] == h
        assert read('mix')['plan'] == digest(ROOT/'analysis/buoyant_mix_plan.md')
    scores = np.asarray(raw['scores'])
    good = scores.min(2) >= .8
    assert np.trace(good) == 48 and good.sum() == 64
    for i, j in zip(*np.where(good & ~np.eye(48, dtype=bool))):
        a, b = PROGRAMS[i], PROGRAMS[j]
        assert {a[0], b[0]} == {1, 4} and a[1:] == b[1:]
    assert list(map(int, raw['rows'])) == list(module.SEEDS)
    count = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(s, a) for s in module.SEEDS for a in raw['rows'][str(s)]]
        for seed, arm, result in pool.map(module.run, jobs):
            expected = raw['rows'][str(seed)][arm]
            assert result.keys() == expected.keys()
            for field, value in expected.items():
                if field != 'elapsed':
                    assert result[field] == value, (name, seed, arm, field)
            count += 2*len(expected['ledger'])
    assert count == report['games']
    return count


if __name__ == '__main__':
    for key, mod in zip(('guard', 'study', 'followup'), (buoyant_guard, buoyant_study, buoyant_followup)):
        print(key, verify(key, mod), flush=True)
    verify_room()
    print('360 classroom games, committed states and grades OK')

