"""Exploratory E32 policy interventions with the original live detector and budget."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.loom_growth import (
    ARMS, BUDGET, Learner, Memory, RESULT, ROOT, SEEDS, checked, hashes, load, packed, symbols,
)

PLAN = ROOT / 'analysis/loom_growth_factor_plan.md'
OUT = RESULT.with_name('loom_growth_factor.json')
NAMES = ('independent', 'set', 'rotated', 'program', 'offset')


class Intervention(Learner):
    """Only the predictable prior changes. All remaining state transitions are inherited."""

    def __init__(self, method: str):
        if method not in NAMES:
            raise ValueError(method)
        self.method = method
        super().__init__(ARMS['archive'])

    def prior(self) -> np.ndarray:
        if self.archive.sum() == 0:
            return super().prior()
        joint = self.archive.reshape(3, 24) / self.archive.sum()
        phase = joint.sum(axis=0)
        base = np.full((3, 24), .25/72)
        if self.method == 'independent':
            factor = np.outer(joint.sum(1), phase)
            prior = base + .25*factor + .5*phase/3
            original = super().prior().reshape(3, 24)
            for axis in (0, 1):
                assert np.allclose(original.sum(axis), prior.sum(axis), atol=1e-14, rtol=0.)
        elif self.method == 'set':
            prior = base + .75*(phase > 0)/(3*np.count_nonzero(phase))
        elif self.method == 'rotated':
            prior = np.roll(super().prior().reshape(3, 24), 1, axis=1)
        elif self.method == 'program':
            prior = base + .75*joint
        else:
            prior = base + .75*phase/3
        return prior.ravel()


def run(method: str, x: np.ndarray, t: np.ndarray, y: np.ndarray, eps: np.ndarray) -> dict:
    """Each action receives its own visible ring responses, with no course boundaries."""
    student = Intervention(method)
    mem = Memory(student.policy)
    action, monitor = np.zeros((2, len(x)), dtype=bool)
    rounds, alarms, begin = [], [], None
    for j in range(len(x)):
        bands, mode = student.request()
        obs = mem.observe(x[j:j+1], eps[j:j+1], bands)
        a, _ = student.offer(obs, int(t[j]))
        action[j] = a
        monitor[j] = mode == 'probe'
        status = student.settle(None if mode == 'free' else bool(a == y[j]))
        if mode == 'fit' and begin is None:
            begin = j
        if status == 'alarm':
            alarms.append(j)
        if status in ('admit', 'freeze'):
            winner = student.route if status == 'admit' else None
            mem.close(winner)
            rounds.append([begin, j+1, -1 if winner is None else winner])
            begin = None
    if begin is not None:
        rounds.append([begin, len(y), -2])
        mem.close(None)
    resources = dict(created=mem.created, histories=mem.histories, shadow=mem.shadow,
                     peak=mem.peak, held=mem.held, final=len(mem.rings))
    return dict(actions=packed(action), probe=packed(monitor), rounds=rounds, alarms=alarms,
                paid=BUDGET-student.remaining, hits=int(np.count_nonzero(action == y)),
                resources=resources)


def student(seed: int) -> tuple:
    moves, t, _, _, y, noise = checked(seed, load())
    x = symbols(moves[:, :72].astype(int))
    return str(seed), {name: run(name, x, t, y, noise) for name in NAMES}


def inputs() -> dict:
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in (RESULT, Path(__file__), PLAN)}


def main() -> None:
    start = perf_counter()
    assert json.loads(RESULT.read_bytes())['sources'] == hashes()
    records = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for key, row in pool.map(student, SEEDS):
            records[key] = row
            if int(key) % 8 == 0:
                print(key, round(perf_counter()-start, 2), flush=True)
    data = dict(sources=inputs(), records=records)
    if OUT.exists():
        assert json.loads(OUT.read_bytes()) == data
    else:
        with OUT.open('x') as f:
            json.dump(data, f, separators=(',', ':'))
    print('Replayed the five interventions', perf_counter()-start)


if __name__ == '__main__':
    main()
