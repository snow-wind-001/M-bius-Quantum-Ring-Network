"""Repeat identical interactive protocol with new local evidence policies and seeds."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from experiments import dune_study as base
from mqr.studies.dune_island import ARMS, Local

SEEDS = range(28201, 28233)
PLAN = base.ROOT/'analysis/dune_island_plan.md'
FILE = base.OUT/'dune_island.json'


def inputs() -> dict:
    paths = (Path(__file__), PLAN, base.ROOT/'mqr/studies/dune_island.py')
    return dict(base.inputs(), **{str(p.resolve().relative_to(base.ROOT)): sha256(p.read_bytes()).hexdigest()
                                  for p in paths})


def run(job: tuple) -> tuple:
    learners = []
    def new(name):
        learners.append(Local(name))
        return learners[0]
    saved = base.Learner
    try:
        base.Learner = new
        s, arm, row = base.run(job)
    finally:
        base.Learner = saved
    audit = learners[0].audit
    for a, rec in zip(audit,row['ledger'],strict=True):
        rec.update(credit=list(a[0]), active=a[1], proposed=a[2])
    return s, arm, row


def main() -> None:
    h = inputs()
    base.rotated()
    grid = base.paper(2807000)
    cases = {seed: {} for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed, arm, row in pool.map(run, [(s, a) for s in SEEDS for a in ARMS]):
            cases[seed][arm] = row
            if arm == ARMS[-1]:
                print(seed, flush=True)
    assert inputs() == h
    FILE.write_text(json.dumps(dict(inputs=h, scores=grid.tolist(), rows=cases),
                               allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
