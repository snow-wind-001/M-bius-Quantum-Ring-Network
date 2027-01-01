"""Independent noisy readout experiment on new same-board histories."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.tidal_orth import sign
from experiments.tidal_orth_noise_games import BLOCK, PANEL, PLAN, RAW
from mqr.studies.tidal_orth import DIM, LENGTH, SLOTS
from mqr.studies.tidal_orth_noise import CODES, Transfer, read, shifted

DEST = RAW.with_name('tidal_orth_noise.json')


def evaluate_panel(code: str, panel: np.ndarray, eps: np.ndarray) -> dict:
    """For each lesson and teacher, count correct responses under each program."""
    hat, r2 = read(code, panel, eps)
    grid = []
    for i in range(SLOTS):
        t = 6 * i + np.arange(len(panel)) % 6
        a = shifted(panel, t)
        b = 2. * (shifted(hat, t) > 0.) - 1.
        grid.append(((len(panel) + a.T @ b) / 2).astype(int))
    return dict(grid=np.asarray(grid).tolist(), r2=r2.tolist(),
                mse=np.mean((hat-panel)**2, axis=0).tolist(),
                exact=((hat > 0.) == (panel > 0.)).sum(0).tolist())


def interact(rec: dict, x: np.ndarray, z: np.ndarray, r2: np.ndarray, shared: bool) -> dict:
    """Grade only after the student's precommitted action and purchase."""
    learner = Transfer(shared)
    t = np.asarray(rec['queries'])
    y = x[np.arange(len(x)), (t + np.repeat(rec['shifts'], BLOCK)) % LENGTH] > 0.
    scores = shifted(z, t)
    reliability = shifted(np.tile(r2, (len(t), 1)), t)
    programs, actions, purchases, saved = [], [], [], {}
    for i, block in enumerate(rec['order']):
        trace = [learner.estimate()]
        for j in range(i * BLOCK, (i + 1) * BLOCK):
            a, buy = learner.offer(scores[j], reliability[j])
            actions.append(a)
            purchases.append(buy)
            learner.settle(bool(a == y[j]) if buy else None)
            if buy:
                trace.append(learner.estimate())
        programs.append(trace)
        learner.finish(block)
        saved[block] = trace[-1]
        assert saved == learner.archive
    assert learner.paid == sum(purchases)
    return dict(trace=programs, actions=np.packbits(actions).tobytes().hex(),
                purchases=np.packbits(purchases).tobytes().hex(),
                paid=learner.paid, hit=(np.asarray(actions) == y).reshape(-1, BLOCK).sum(1).tolist())


def main() -> None:
    raw = json.loads(RAW.read_bytes())
    core = Path(__file__).resolve().parents[1] / 'mqr/studies'
    assert raw['plan'] == sha256(PLAN.read_bytes()).hexdigest()
    out = dict(games=sha256(RAW.read_bytes()).hexdigest(), plan=raw['plan'],
               source=sha256(Path(__file__).read_bytes()).hexdigest(),
               core=[sha256((core / f'tidal_orth{r}.py').read_bytes()).hexdigest()
                     for r in ('', '_noise')], study={})
    panel = sign(raw['panel'])
    inputs = {s: sign(rec['history']) for s, rec in raw['streams'].items()}
    pert = np.random.default_rng(3080817)
    eps = pert.standard_normal((PANEL, DIM))
    noise = {s: pert.standard_normal((len(x), DIM)) for s, x in inputs.items()}
    times = {}
    for code in CODES:
        results = evaluate_panel(code, panel, eps)
        results['students'] = {}
        costs = []
        for s, rec in raw['streams'].items():
            start = perf_counter()
            z, r2 = read(code, inputs[s], noise[s])
            mid = perf_counter()
            warm = interact(rec, inputs[s], z, r2, True)
            end = perf_counter()
            cold = interact(rec, inputs[s], z, r2, False)
            costs.append([mid - start, end - mid, perf_counter() - end])
            results['students'][s] = dict(warm=warm, cold=cold)
        out['study'][code] = results
        times[code] = np.mean(costs, axis=0).tolist()
        print(code, np.mean(results['r2']), np.mean(results['mse']),
              np.mean([r['warm']['paid'] for r in results['students'].values()]))
    if DEST.exists():
        old = json.loads(DEST.read_bytes())
        old.pop('elapsed')
        assert old == out
        print('Replayed admissions and exams.')
    else:
        with DEST.open('x') as f:
            json.dump(dict(out, elapsed=times), f, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    main()
