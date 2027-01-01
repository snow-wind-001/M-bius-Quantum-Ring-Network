"""Re-run settled lessons, test E9 fallback and verify post-publication storage."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json

import numpy as np

from experiments.orbit_online import DATA, ROOT, history, inputs, load, questions, study, version
from mqr.studies.orbit_checkpoint import restore
from mqr.studies.orbit_state import Encoder


def replay(seed: int) -> dict:
    expected = json.loads((DATA/f'orbit_{seed}.json').read_text())
    actual = json.loads(json.dumps(study(seed, save=False), allow_nan=False))
    for obj in (expected, actual):
        for run in obj['results']:
            for metric in ('seconds', 'eval_seconds'):
                del run['cost'][metric]
    if expected != actual:
        raise ArithmeticError(f'Study or artifact changed for {seed}')
    payload = (DATA/f'weave_banks_{seed}.e9').read_bytes()
    event, forms = inputs()
    source = load(payload, version())
    enc = Encoder(source.book, event)
    blob = (DATA/f'orbit_{seed}.e10').read_bytes()
    learner = restore(blob, source, hashlib.sha256(payload).hexdigest(), enc)
    if hashlib.sha256(blob).hexdigest() != expected['results'][2]['checkpoint']['digest']:
        raise ValueError('Unexpected committed boundary')
    # Fresh independent old-behavior test, never used by an admission or closure gate.
    panel = np.vstack([history(seed, 30, i, 30).moves for i in range(8)])
    frame = enc.encode(panel, tuple(sorted(learner.stored)), learner.folded)
    reference = enc.encode(panel, (0,), False)
    if frame.dense != 1 or not np.array_equal(reference.base, frame.base):
        raise ValueError('Original slot changed after closure')
    old = {}
    for group, q, text in questions(seed, source, forms):
        before = source.response(reference.base, q, text)
        after = learner.respond(frame, q, text)
        item = old.setdefault(group, dict(actions=0, flips=0, error=0.))
        item['actions'] += len(before)
        item['flips'] += int(((before >= 0) != (after >= 0)).sum())
        item['error'] = max(item['error'], float(np.max(np.abs(before-after))))
    return dict(seed=seed, lessons=len(learner.ledger), old=old, rerun=True,
                closure_error=learner.check(), stored=sorted(learner.stored))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(replay, range(9301, 9333)))
    all_groups = [g for row in rows for g in row['old'].values()]
    report = dict(students=rows, runs=len(rows)*6, actions=sum(g['actions'] for g in all_groups),
                  changed=sum(g['flips'] for g in all_groups), error=max(g['error'] for g in all_groups))
    (ROOT/'analysis/results/orbit_replay.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report['actions'], report['changed'], report['error'])
