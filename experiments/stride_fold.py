"""E11 label-free D/E shutdown over fresh legal histories and 32 frozen E10 parents."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.orbit_online import DATA, ROOT, inputs, load, version
from experiments.stride_arena import draw
from mqr.studies import orbit_checkpoint
from mqr.studies.orbit_state import Encoder as Old
from mqr.studies.stride_fold import ALL, FoldStream, GuardedEncoder, compare
from mqr.studies.stride_state import Encoder

REPORT = ROOT/'analysis/results/stride_fold.json'
PARENTS = tuple(range(9301, 9333))
START = 159_000_000
COUNTS = (16, 16, 8)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class Corrupt(FoldStream):
    """Inject exactly one wrong low bit in the E signature on one row per panel layout."""

    def _close(self, block: int, points: np.ndarray) -> np.ndarray:
        code = super()._close(block, points)
        if block == 4:
            code[0] ^= 1
        return code


class FaultEncoder(GuardedEncoder):
    _stream_type = Corrupt


def panels(source: int) -> tuple:
    """16 calibration, 16 independent validation, eight service batches. Ignore all labels."""
    seed = START+(source-PARENTS[0])*100
    waves = [draw(seed+i, 2*(i % 13)).moves for i in range(sum(COUNTS))]
    layouts = [np.sort(rows[0, :20]).astype(np.uint8).tobytes() for rows in waves]
    if len(set(layouts)) != len(layouts):
        raise RuntimeError('Shared opening layout')
    a, b, _ = COUNTS
    fingerprint = digest(b''.join(x.astype('<i8').tobytes() for x in waves))
    return waves[:a], waves[a:a+b], waves[a+b:], fingerprint


def one(source: int, event: np.ndarray, tag: str) -> dict:
    """Pure state verification. No E11 student training or evaluation file is opened."""
    e9 = (DATA/f'weave_banks_{source}.e9').read_bytes()
    e10 = (DATA/f'orbit_{source}.e10').read_bytes()
    named = load(e9, tag)
    parent = orbit_checkpoint.restore(e10, named, digest(e9), Old(named.book, event))
    dense = Encoder(parent, event)
    guarded = GuardedEncoder(parent, event)
    witnesses, checks, fresh, fingerprint = panels(source)
    begin = perf_counter()
    gate = guarded.verify(witnesses, checks)
    verification = perf_counter()-begin
    if not gate['folded']:
        raise ArithmeticError('E10 retained continuous D/E, equality test failed')
    total = dict(rows=0, changed=0, old_rows=0, extra_signs=0, products=0)
    time_dense = time_compact = 0.
    for i, moves in enumerate(fresh):
        frames = {}
        for model in ((dense, guarded) if i % 2 == 0 else (guarded, dense)):
            begin = perf_counter()
            frames[model] = model.encode(moves, ALL)
            elapsed = perf_counter()-begin
            if model is dense:
                time_dense += elapsed
            else:
                time_compact += elapsed
        before, after = frames[dense], frames[guarded]
        stats = compare(before, after)
        for key, val in stats.items():
            total[key] += val
        if stats['changed'] or after.dense != 1:
            guarded.disable()
            raise ArithmeticError('Independent serving check failed')
    # A different encoder injects a hardware-like corrupt byte before decoding.
    fault = FaultEncoder(parent, event)
    rejection = fault.verify(witnesses[:1], checks[:1])
    fallback = fault.encode(fresh[0])
    baseline = dense.encode(fresh[0])
    clean = np.array_equal(baseline.bits, fallback.bits) and np.array_equal(baseline.base, fallback.base)
    if rejection['folded'] or rejection['changed'] != 2 or fallback.dense != 3 or not clean:
        raise ArithmeticError('Incorrect fault handling')
    cost = dict(state=after.state_bytes, peak=after.peak_bytes, dense=after.dense,
                previous=before.state_bytes, previous_peak=before.peak_bytes, previous_dense=before.dense,
                output=after.output_bytes, write=after.write_bytes, decode=after.decode_bytes,
                decode_shared=after.decode_shared_bytes, extra=after.extra.nbytes//len(after.bits),
                model_event=guarded.event.nbytes)
    return dict(source=source, e9=digest(e9), e10=digest(e10), layouts=fingerprint,
                gate=gate, service=total, fault=rejection, fallback=clean, bytes=cost,
                seconds=dict(verify=verification, dense=time_dense, compact=time_compact))


def main() -> None:
    event, _ = inputs()
    tag = version()
    cases = [one(source, event, tag) for source in PARENTS]
    rows = sum(d['gate']['rows']+d['service']['rows'] for d in cases)
    aggregate = dict(rows=rows, extra_signs=rows*8, products=rows*160,
                     changed=sum(d['gate']['changed']+d['service']['changed'] for d in cases),
                     folded=sum(d['gate']['folded'] for d in cases),
                     rejected=sum(not d['fault']['folded'] and d['fallback'] for d in cases),
                     seconds={k:sum(x['seconds'][k] for x in cases) for k in cases[0]['seconds']})
    files = [Path(__file__).resolve(), ROOT/'mqr/studies/stride_fold.py',
             ROOT/'mqr/studies/stride_state.py', ROOT/'mqr/studies/stride_student.py',
             ROOT/'experiments/stride_arena.py', ROOT/'experiments/orbit_arena.py',
             ROOT/'mqr/studies/orbit_state.py', ROOT/'mqr/studies/orbit_checkpoint.py',
             ROOT/'mqr/studies/factor_student.py', DATA/'bridge_qwen.npz']
    report = dict(provenance={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in files},
                  seed_start=START, stride=100, counts=COUNTS, rows_per_layout=32,
                  event_digest=digest(event.tobytes()), parent_version=tag, summary=aggregate, data=cases)
    REPORT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print(aggregate, cases[0]['bytes'])


if __name__ == '__main__':
    main()
