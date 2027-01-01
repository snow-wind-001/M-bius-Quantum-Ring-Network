"""Correct balanced-signal reliability on prior data and a new fixed cohort."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from analysis.reef_memory_check import WITNESS, certificate
from experiments.tidal_orth import sign
from experiments.tidal_orth_games import ROOT, decode, games, load, play
from experiments.tidal_orth_noise import (CODES, DEST as OLDRUN, DIM, PANEL, RAW as OLD,
                                          evaluate_panel, interact)
from experiments.tidal_orth_noise_games import student
from mqr.studies.tidal_orth_noise import ALPHA, LENGTH, read as raw_read

PLAN = ROOT / 'analysis/tidal_orth_calibration_plan.md'
RAW = OLD.with_name('tidal_orth_calibrated_games.json')
DEST = OLD.with_name('tidal_orth_calibrated.json')


def write_once(path: Path, data: dict, times: dict) -> None:
    """Check non-timing results on every replay."""
    if path.exists():
        prev = json.loads(path.read_bytes())
        prev.pop('elapsed')
        assert data == prev
    else:
        with path.open('x') as f:
            json.dump(dict(data, elapsed=times), f, allow_nan=False, separators=(',', ':'))


def new_streams(plan: str, old: dict) -> dict:
    start = perf_counter()
    seen = set()
    for prior in (load(), old):
        for rec in [prior['panel']] + [s['history'] for s in prior['streams'].values()]:
            seen.update(row.tobytes() for row in decode(rec)[:, :LENGTH].astype('u1'))
    n_before = len(seen)
    menu = certificate()['menu']
    common = play(np.asarray(WITNESS), menu)
    panel = games(np.random.default_rng(3090009), PANEL)
    streams = {str(s): student(s) for s in range(30901, 30965)}
    for game in [panel] + [decode(rec['history']) for rec in streams.values()]:
        for row in game:
            key = row[:LENGTH].astype('u1').tobytes()
            assert key not in seen and play(row, menu) == common
            seen.add(key)
    data = dict(plan=plan, simulator=sha256(Path(__file__).read_bytes()).hexdigest(),
                distinct=len(seen) - n_before, suffix=list(WITNESS[LENGTH:]), legal=menu,
                panel=panel[:, :LENGTH].tobytes().hex(), streams=streams)
    write_once(RAW, data, dict(verified=perf_counter() - start))
    print('Fresh legal prefixes', data['distinct'], flush=True)
    return data


def reliability(code: str, h: np.ndarray) -> np.ndarray:
    """Convert optimal reconstruction coefficients into per-lag R²."""
    return h if code == 'digital' else ALPHA * h


def read(code: str, x: np.ndarray, eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The linear scores stay unchanged. Digitally stored signs are observed directly."""
    z, h = raw_read(code, x, eps)
    return z, reliability(code, h)


def run(data: dict, seed: int, orig: dict | None = None) -> tuple[dict, dict]:
    panel = sign(data['panel'])
    inputs = {s: sign(rec['history']) for s, rec in data['streams'].items()}
    pert = np.random.default_rng(seed)
    eps = pert.standard_normal((PANEL, DIM))
    noise = {s: pert.standard_normal((len(x), DIM)) for s, x in inputs.items()}
    study, times = {}, {}
    for code in CODES:
        result = evaluate_panel(code, panel, eps)
        if orig is not None:
            assert result['grid'] == orig[code]['grid']
        result['r2'] = reliability(code, np.asarray(result['r2'])).tolist()
        result['students'] = {}
        costs = []
        for s, rec in data['streams'].items():
            start = perf_counter()
            z, r2 = read(code, inputs[s], noise[s])
            mid = perf_counter()
            warm = interact(rec, inputs[s], z, r2, True)
            end = perf_counter()
            cold = interact(rec, inputs[s], z, r2, False)
            costs.append([mid - start, end - mid, perf_counter() - end])
            result['students'][s] = dict(warm=warm, cold=cold)
        study[code] = result
        times[code] = np.mean(costs, axis=0).tolist()
        print(seed, code, np.mean(result['r2']), np.mean(result['mse']),
              np.mean([r['warm']['paid'] for r in result['students'].values()]), flush=True)
    return study, times


def main() -> None:
    plan = sha256(PLAN.read_bytes()).hexdigest()
    raw = json.loads(OLD.read_bytes())
    fresh = new_streams(plan, raw)
    prev = json.loads(OLDRUN.read_bytes())
    old_results, t1 = run(raw, 3080817, prev['study'])
    results, t2 = run(fresh, 3090817)
    src = [sha256(p.read_bytes()).hexdigest() for p in [OLD, OLDRUN, RAW, Path(__file__)]]
    write_once(DEST, dict(plan=plan, src=src, retrospective=old_results, study=results),
               dict(retrospective=t1, study=t2))


if __name__ == '__main__':
    main()
