"""Prospective E29 memory fee test on fresh student streams and legal histories."""

from __future__ import annotations

from hashlib import sha256
import json
import random

import numpy as np

from experiments import reef_memory as base
from mqr.studies.reef_memory_active import ARMS, Guarded

FILE = base.RAW.with_name('reef_memory_active.json')
SEEDS = range(29801, 29897)


def inputs() -> dict:
    paths = ('analysis/reef_memory_active_plan.md', 'experiments/reef_memory_active.py',
             'mqr/studies/reef_memory_active.py')
    return {**base.inputs(), **{p: sha256((base.ROOT / p).read_bytes()).hexdigest()
                                for p in paths}}


def run(seed: int, role: str, probabilities: np.ndarray, pairs: np.ndarray,
        labels: np.ndarray) -> dict:
    """Post the corresponding bit iff there was a purchase before the move."""
    student = Guarded(role)
    records, protected = [], {}
    offset = 0
    for frame, target in base.curriculum(seed):
        student.begin(frame)
        path, choices, buys = [student.program()], [], []
        for _ in range(16):
            action, paid = student.offer(probabilities[offset], pairs[offset])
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
    for seed in [29800017, *SEEDS]:
        rng = random.Random(seed if seed == 29800017 else 29800000 + seed)
        for _ in range(base.PANEL if seed == 29800017 else base.PER_STUDENT):
            game, failed = base.draw(rng)
            records.append(game)
            dropped += failed
    print('games', len(records), 'excluded', dropped, flush=True)
    prefix, pairs, lags, truth, labels = base.unpack(records)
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
        assert results['queue'] == results['split']
        assert results['split']['ledger'][0] == results['independent']['ledger'][0]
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

