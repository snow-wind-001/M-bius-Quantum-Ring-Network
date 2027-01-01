"""New paired replication with a proof of local identification, even under arbitrary switches."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from experiments.arc_study import features, run, inputs, WORLDS, ROOT, OUT
from mqr.studies.arc_protocol import Lesson
from mqr.studies.arc_certificate import Certified, PredictionOnly

SEEDS = tuple(range(31201, 31249))
BUILDERS = {'cert': Certified, 'local': Certified, 'path': Lesson, 'direct': Certified, 'passive': PredictionOnly}
PATH = OUT / 'arc_certificate.json'
BANK = None


def lock() -> dict:
    return {**inputs(), **{str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), ROOT/'mqr/studies/arc_certificate.py', ROOT/'analysis/arc_certificate_plan.md')}}


def batch(seed: int) -> dict:
    out = {}
    for count in WORLDS:
        arms = {a: run(BANK, seed, count, a, b) for a, b in BUILDERS.items()}
        for k in ('first', 'tasks', 'initial'):
            assert arms['direct'][k] == arms['cert'][k]
        for ref, passive, cert in zip(*(arms[a]['tasks'] for a in ('local', 'passive', 'cert'))):
            assert ref['path'][-1] == passive['path'][-1] == cert['path'][-1]
            assert cert['certified'] and len(cert['path']) <= 6
            assert len(ref['path']) == len(passive['path'])
        out[str(count)] = arms
    return out


def init(bank: tuple) -> None:
    global BANK
    BANK = bank


def main() -> None:
    t = perf_counter()
    runs = []
    with ProcessPoolExecutor(max_workers=3, initializer=init, initargs=(features(),)) as jobs:
        for i, row in enumerate(jobs.map(batch, SEEDS)):
            runs.append(row)
            if i%8 == 7:
                print(i+1, round(perf_counter()-t, 2))
    result = dict(inputs=lock(), runs=runs)
    if PATH.exists():
        previous = json.loads(PATH.read_bytes())
        for data in (result, previous):
            for row in data['runs']:
                for world in row.values():
                    for run_ in world.values():
                        run_.pop('timing')
        assert previous == result
    else:
        PATH.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
