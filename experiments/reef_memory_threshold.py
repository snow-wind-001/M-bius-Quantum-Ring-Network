"""Repeat E29 under a common confidence cutoff and stronger independent controls."""

import json
from hashlib import sha256
import random

import numpy as np

from experiments.reef_memory_active import base, inputs as upstream
from mqr.studies.reef_memory_active import Guarded, MUL

FILE = base.RAW.with_name('reef_memory_threshold.json')
SEEDS = range(29901, 29965)
ARMS = ('split', 'independent', 'low', 'lower', 'single', 'queue')


class Threshold(Guarded):
    """One posterior condition shared between independent and calibrated students."""

    def __init__(self, mode: str):
        if mode not in ARMS:
            raise ValueError('Unknown arm')
        self.mode = mode
        super().__init__('split' if mode in ('split', 'single', 'queue') else 'independent')

    def verified(self) -> bool:
        if self.mode in ('split', 'independent'):
            return super().verified()
        if self.active is None or self.paid - self.start < 2:
            return False
        k = MUL[self.active].index(self.program())
        posterior = self.likelihood * (.25 * self.shared + .75 / 8)
        return bool(posterior[k] >= (.90 if self.mode == 'lower' else .95) * posterior.sum())


def inputs() -> dict:
    paths = ('analysis/reef_memory_threshold_plan.md', 'experiments/reef_memory_threshold.py')
    return {**upstream(), **{p: sha256((base.ROOT / p).read_bytes()).hexdigest() for p in paths}}


def run(seed: int, role: str, pr: np.ndarray, pairs: np.ndarray, labels: np.ndarray) -> dict:
    """Retain decisions and purchases before observing the selected bit."""
    student = Threshold(role)
    records, protected = [], {}
    offset = 0
    for frame, target in base.curriculum(seed):
        student.begin(frame)
        path, choices, buys = [student.program()], [], []
        for _ in range(16):
            action, paid = student.offer(pr[offset], pairs[offset])
            assert frame not in protected or not paid
            choices.append(action)
            buys.append(int(paid))
            student.settle(bool(action == labels[offset, target]) if paid else None)
            if paid:
                path.append(student.program())
            offset += 1
        student.finish()
        protected.setdefault(frame, path[-1])
        assert all(student.bank[k] == g for k, g in protected.items())
        records.append(dict(frame=frame, target=target, trace=path, acts=choices, buys=buys))
    assert offset == len(pairs) == base.PER_STUDENT
    return dict(ledger=records, paid=student.paid, shared=student.shared.tolist())


def main() -> None:
    lock = inputs()
    old = json.loads(FILE.read_bytes()) if FILE.exists() else None
    if old:
        assert old['inputs'] == lock
    records, dropped = [], 0
    for seed in [29900017, *SEEDS]:
        rng = random.Random(seed if seed == 29900017 else 29900000 + seed)
        for _ in range(base.PANEL if seed == 29900017 else base.PER_STUDENT):
            game, failed = base.draw(rng)
            records.append(game)
            dropped += failed
    print('games', len(records), 'excluded', dropped, flush=True)
    prefix, pairs, lags, _, labels = base.unpack(records)
    pr = {}
    for mode in ('ring', 'queue'):
        posterior, _ = base.observe(mode, 32, prefix.tolist(), prefix, lags)
        pr[mode] = base.predict(posterior, pairs)
    assert np.array_equal(pr['ring'], pr['queue'])
    chosen = base.actions(pr['ring'][:base.PANEL], pairs[:base.PANEL])
    grid = (labels[:base.PANEL, :, None] == chosen[:, None, :]).sum(0)
    streams = {}
    for j, seed in enumerate(SEEDS):
        sl = slice(base.PANEL + j * base.PER_STUDENT, base.PANEL + (j + 1) * base.PER_STUDENT)
        results = {}
        for role in ARMS:
            p = pr['queue' if role == 'queue' else 'ring']
            results[role] = run(seed, role, p[sl], pairs[sl], labels[sl])
        assert results['queue'] == results['single']
        assert results['single']['ledger'][0] == results['low']['ledger'][0]
        streams[str(seed)] = results
    data = dict(inputs=lock, records=records, dropped=dropped, grid=grid.tolist(), streams=streams)
    assert lock == inputs()
    if old:
        assert old == data
        print('All purchases, forecasts, trajectories and panels reproduced')
    else:
        FILE.write_text(json.dumps(data, allow_nan=False, separators=(',', ':')) + '\n')
    print('accepted', len(streams), flush=True)


if __name__ == '__main__':
    main()

