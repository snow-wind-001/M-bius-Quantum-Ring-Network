"""E10. Replay paid predictions and verdicts to reconstruct all accepted bindings."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import numpy as np

from mqr.studies.orbit_student import Orbit, Trial
from mqr.studies.weave_named import Named, _pack, _unpack


def seal(student: Orbit, source_id: str, receipts: list, witness: list | None = None) -> bytes:
    """Keep no raw trajectories. The parent E9 file is referenced by digest."""
    if student.busy or len(student.ledger) != len(receipts):
        raise ValueError('Need one complete receipt per lesson')
    if student.folded and student.mode != 'compact' and not witness:
        raise ValueError('Need the original unlabelled closure witnesses')
    student.check()
    data = dict(schema='orbit/1', mode=student.mode, root=source_id, receipts=receipts,
                folded=student.folded, witness=witness, codes=student.codes,
                paid=sum(r['paid'] for r in student.ledger), stored=sorted(student.stored),
                awake=sorted(student.awake), aliases=student.aliases)
    body = json.dumps(data, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(body).digest()+body


def receipt(trial: Trial, seed: int, paid_bits: list) -> dict:
    """Record only the purchased feature rows and signed verdicts needed for replay."""
    if not trial.result or len(paid_bits) != len(trial.trace):
        raise ValueError('Unsettled trial')
    return dict(prompts=list(map(_pack, trial.prompts)), words=trial.words.copy(), seed=seed,
                steps=[dict(bits=deepcopy(bits), paid=row['rows'].copy(), correct=row['correct'].copy(),
                            actions=[row['actions'][i] for i in row['rows']])
                       for row, bits in zip(trial.trace, paid_bits)])


def close(student: Orbit, encoder, layouts: list) -> dict:
    """Replay with no B/C rings before committing a compact serving representation."""
    if (student.busy or student.folded or len(student.stored) < 2 or not layouts
            or encoder.book is not student.source.book):
        raise ValueError('Need a settled multi-ring student and an independent check')
    slots = tuple(sorted(student.stored))
    mismatches = rows = 0
    for moves in layouts:
        full = encoder.encode(moves, slots, False)
        off = encoder.encode(moves, slots, True)
        if off.dense != 1 or full.dense != len(slots):
            raise ArithmeticError('Ring switch did not take effect')
        rows += len(full.base)
        mismatches += int(np.count_nonzero(np.any(full.bits != off.bits, axis=(1, 2))
                                           | np.any(full.base != off.base, axis=(1, 2))))
    student.check()
    if mismatches == 0 and rows > 0 and off.state_bytes < full.state_bytes:
        student.folded = True
    return dict(folded=student.folded, rows=rows, changed=mismatches, before=full.state_bytes,
                after=off.state_bytes, peak=off.peak_bytes)


def restore(blob: bytes, source: Named, source_id: str, encoder=None) -> Orbit:
    """Recompute controls from the receipt ledger. This is a checksum, not authentication."""
    if len(blob) < 32 or hashlib.sha256(blob[32:]).digest() != blob[:32]:
        raise ValueError('Corrupt checkpoint')
    data = json.loads(blob[32:])
    if data['root'] != source_id or data['schema'] != 'orbit/1':
        raise ValueError('Wrong predecessor')
    student = Orbit(source, data['mode'])
    receipts = []
    for record in data['receipts']:
        trial = Trial(student, record['seed'])
        paid_bits = []
        for j, step in enumerate(record['steps']):
            k = int(j >= 8)
            q = _unpack(record['prompts'][k], source.book.base.keys[0].dtype)
            x = np.ones((16, 3, 4), dtype=int)
            x[:, len(student.shadow):] = 0
            rows = step['paid']
            if rows:
                x[rows] = np.asarray(step['bits'])
            action, mask = trial.offer(x, q, record['words'][k])
            if np.flatnonzero(mask).tolist() != rows or action[mask].tolist() != step['actions']:
                raise ValueError('The committed decisions do not match')
            paid_bits.append(x[mask].tolist())
            trial.feedback(step['correct'])
        receipts.append(receipt(trial, record['seed'], paid_bits))
    if data['witness'] is not None:
        if encoder is None or encoder.book is not source.book:
            raise ValueError('Must replay ring closure with the original encoder')
        close(student, encoder, [np.array(m) for m in data['witness']])
    if seal(student, source_id, receipts, data['witness']) != blob:
        raise ValueError('Checkpoint does not replay')
    return student
