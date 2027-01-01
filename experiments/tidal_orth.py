"""Offline replay of precommitted actions on E30 histories with purchased correctness."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np

from experiments.tidal_orth_games import PANEL, RAW, STEPS, decode, load, symbols
from mqr.studies.tidal_orth import (BLOCK, DIM, LENGTH, MODES, RELATIVE, SLOTS, Memory,
                                     Offsets, Ridge, linear_decoder)

ARMS = (*MODES, 'reset', 'unaligned', 'spin_bank', 'direct_bank')
DEST = RAW.with_name('tidal_orth.json')


def sign(history: str) -> np.ndarray:
    return symbols(decode(history)[:, :LENGTH].astype(int))


def score_features(name: str, z: np.ndarray) -> np.ndarray:
    return z @ RELATIVE.T if name == 'spin_bank' else z


def inspect_memory(mem: Memory, x: np.ndarray, h: np.ndarray) -> dict:
    """External best linear decoder. The student never receives these labels."""
    if mem.mode in MODES[:3]:
        decoder, var = linear_decoder(mem.mode)
        xhat = h @ decoder.T
    else:
        var = np.ones(LENGTH)
        xhat = Memory('direct').read(h, np.zeros(len(x), dtype=int))
    return dict(r2=var.tolist(), hit=((xhat > 0.) == (x > 0.)).sum(0).tolist(),
                mse=np.square(xhat - x).mean(0).tolist(),
                bytes=h.nbytes // len(x), static=sum(a.nbytes for a in vars(mem).values()
                                                     if hasattr(a, 'nbytes')))


def base(name: str) -> str:
    return name.split('_')[0] if name in MODES or name.endswith('_bank') else 'spin'


def engage(name: str, z: np.ndarray, y: np.ndarray) -> tuple:
    """Buy a receipt after every decision. Keep traces only for the outside examiner."""
    bank = name.endswith('_bank')
    learner = Offsets(name == 'direct_bank') if bank else Ridge(z.shape[1])
    versions, acts, steps = [], [], []
    for i in range(SLOTS):
        if name == 'reset':
            learner = Ridge(DIM)
        def snapshot():
            return learner.program() if bank else learner.w.copy()
        trace = [snapshot()]
        for j in range(i * BLOCK, i * BLOCK + BLOCK):
            a = learner.offer(z[j])
            acts.append(a)
            steps.append(learner.settle(a == bool(y[j])))
            trace.append(snapshot())
        versions.append(trace)
    return np.asarray(versions), np.asarray(acts), np.asarray(steps)


def test_versions(z: np.ndarray, params: np.ndarray, y: np.ndarray, bank: bool) -> np.ndarray:
    """Evaluate one held-out block across chosen snapshots."""
    labels = z[:, params] > 0. if bank else z @ params.T > 0.
    return (labels == y[:, None]).sum(0)


def run_student(name: str, rec: dict, exam: np.ndarray, x_test: np.ndarray) -> tuple:
    """Train first. Then independently inspect all checkpoints on the fixed panel."""
    x = sign(rec['history'])
    t = np.asarray(rec['queries'])
    offset = rec['shift']
    memory = Memory(base(name))
    start = perf_counter()
    h = memory.encode(x)
    middle = perf_counter()
    z = score_features(name, memory.read(h, t if name != 'unaligned' else np.zeros_like(t)))
    stop = perf_counter()
    y = x[np.arange(STEPS), (t + offset) % LENGTH] > 0
    versions, acts, steps = engage(name, z, y)
    end = perf_counter()
    curves, old = [], []
    for i, lesson in enumerate(rec['sequence']):
        q = lesson * 6 + np.arange(PANEL) % 6
        yt = x_test[np.arange(PANEL), (q + offset) % LENGTH] > 0
        ze = exam[lesson]
        def counts(params):
            return test_versions(ze, params, yt, name.endswith('_bank')).tolist()
        curves.append(counts(versions[i]))
        old.append(counts(versions[i:, -1]))
        assert curves[-1][-1] == old[-1][0]
    return dict(curves=curves, old=old, actions=np.packbits(acts).tobytes().hex(),
                hit=(acts == y).reshape(SLOTS, BLOCK).sum(1).tolist(),
                steps=steps.reshape(SLOTS, BLOCK).mean(1).tolist(), moves=int((steps > 0).sum()),
                digest=sha256(versions.tobytes()).hexdigest()), np.diff([start, middle, stop, end])


def benchmark(name: str, x: np.ndarray) -> dict:
    """Batch-one write through post-receipt update. Exclude loaded game and weights."""
    m = Memory(base(name))
    t = np.array([7])
    bank = name.endswith('_bank')
    d = LENGTH if name == 'direct' else DIM
    model = Offsets(name == 'direct_bank') if bank else Ridge(d)
    def measure(i):
        h = m.encode(x[i:i+1])
        z = score_features(name, m.read(h, t if name != 'unaligned' else np.zeros_like(t)))
        a = model.offer(z[0])
        model.settle(a == bool(x[i, 7] == 1))
    for i in range(4):
        measure(i)
    tracemalloc.start()
    measure(4)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    start = perf_counter()
    for i in range(5, 105):
        measure(i)
    return dict(us=(perf_counter() - start) * 1e4, peak=peak)


def main() -> None:
    data = load()
    x = sign(data['panel'])
    core = Path(__file__).resolve().parents[1] / 'mqr/studies/tidal_orth.py'
    out = dict(plan=data['plan'], games=sha256(RAW.read_bytes()).hexdigest(),
               learner=sha256(core.read_bytes()).hexdigest(),
               runner=sha256(Path(__file__).read_bytes()).hexdigest(),
               theory={}, students={})
    elapsed = {}
    for name in ARMS:
        m = Memory(base(name))
        h = m.encode(x)
        if name in MODES:
            out['theory'][name] = inspect_memory(m, x, h)
        exam = []
        for j in range(SLOTS):
            t = j * 6 + np.arange(PANEL) % 6
            z = m.read(h, t if name != 'unaligned' else np.zeros_like(t))
            exam.append(score_features(name, z))
        students = {}
        seconds = []
        for seed, rec in data['streams'].items():
            students[seed], stamp = run_student(name, rec, exam, x)
            seconds.append(stamp)
        elapsed[name] = dict(times=np.mean(seconds, axis=0).tolist(), single=benchmark(name, x))
        out['students'][name] = students
        print(name, np.mean([np.mean(r['hit']) / BLOCK for r in students.values()]), flush=True)
    if DEST.exists():
        old = json.loads(DEST.read_bytes())
        old.pop('elapsed')
        assert old == out
        print('Replayed all streams.')
    else:
        with DEST.open('x') as f:
            json.dump(dict(out, elapsed=elapsed), f, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    main()
