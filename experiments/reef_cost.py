"""E29. Pay for verification based on route reliability, geometry and time remaining."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from experiments import dune_early as upstream
from mqr.studies.dune_agent import H, single
from mqr.studies.dune_consensus import Consensus
from mqr.studies.dune_early import Early
from mqr.studies.dune_forest import Forest
from mqr.studies.reef_cost import Budget, LEVELS, pricing, subsets

protocol = upstream.protocol
SEEDS = range(29601, 29633)
WORLD = 'dispersed'
PAPER = 2964000
ARMS = ('budget', 'late_budget', 'half', 'early', 'vote', 'forest', 'separate', 'static',
        'flat', 'budget_queue', 'budget_table')
FILE = protocol.base.OUT/'reef_cost.json'
ROOT = protocol.base.ROOT
PLAN = ROOT/'analysis/reef_cost_plan.md'


def inputs() -> dict:
    paths = (Path(__file__), PLAN, ROOT/'mqr/studies/reef_cost.py',
             ROOT/'mqr/studies/shore_go.py', ROOT/'experiments/keel_play.py',
             ROOT/'mqr/studies/shoal_agent.py', ROOT/'experiments/shore_go.py')
    return dict(upstream.inputs(), **{
        str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths})


def tables() -> dict:
    """Materialize all global plans once, outside the student timings."""
    specs = []
    size = direct = 0
    for flat in (False, True):
        for p in LEVELS:
            for k in range(8):
                t = pricing(k, p, flat)
                records = t.value.nbytes + t.mass.nbytes
                size += records
                direct += records * (not flat)
                specs.append(dict(k=k, p=p, flat=flat, price=t.price,
                                  errors=t.mean_errors, paid=t.mean_paid, conditional=t.conditional,
                                  unresolved=t.unresolved,
                                  digest=sha256(t.value.tobytes()+t.mass.tobytes()).hexdigest()))
    return dict(specs=specs, bytes=size, budget_bytes=direct,
                setup_bytes=sum(x.nbytes for x in subsets()))


def student(arm: str) -> Consensus | Forest:
    if arm in ('early', 'half'):
        return Early(arm)
    if arm == 'vote':
        return Consensus()
    if arm in ('separate', 'forest'):
        return Forest(arm)
    return Budget(arm.removeprefix('late_'))


def run(job: tuple) -> tuple:
    """Reuse the frozen E28D environment. Instrument each trial without any answer access."""
    learners, records = [], []

    def create(arm: str):
        learner = student(arm)
        learners.append(learner)
        play = learner.offer

        def choose(pair: tuple):
            if not learner.turn:
                meta = dict(first_query=0, kind=-1, level=0., p=0., k=-1,
                            known_lag=single(learner.mask, H) is not None)
                if isinstance(learner, Budget):
                    meta.update(kind=learner.kind, level=learner.probability, p=learner.confidence,
                                k=learner.k)
                records.append(meta)
            action, buy = play(pair)
            if buy and not records[-1]['first_query']:
                records[-1]['first_query'] = learner.turn
            return action, buy

        learner.offer = choose
        return learner

    start = perf_counter()
    with patch.object(protocol, 'Forest', create):
        seed, world, arm, row = protocol.run(job)
    row['time'] = perf_counter() - start
    learner, = learners
    row['counts'] = dict(learner.count)
    row['rounds'] = getattr(learner, 'trials', [])
    row['wins'] = getattr(learner, 'wins', [])
    for event, meta in zip(row['ledger'], records, strict=True):
        assert bool(event['paid']) == bool(meta['first_query'])
        event.update(meta)
    return seed, arm, row


def main() -> None:
    old = json.loads(FILE.read_bytes()) if FILE.exists() else None
    h = inputs()
    grid = protocol.base.paper(PAPER)
    protocol.base.rotated()
    start = perf_counter()
    pre = tables()
    elapsed = perf_counter() - start
    print('precompute', elapsed, pre['bytes'], flush=True)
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
                assert row['budget']['digest'] == row['budget_table']['digest'] == row['budget_queue']['digest']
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
