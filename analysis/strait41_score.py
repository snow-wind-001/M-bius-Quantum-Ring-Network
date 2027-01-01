"""E41A. Sealed scores, paired comparisons, and same-weight history interventions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from analysis.estuary38_stats import _interval
from experiments import strait41_fit as fit
from experiments.inlet40_change import OPS
from mqr.studies.arc_engine import L, R
from mqr.studies.sound39_student import maps_for
from mqr.studies.strait41_space import adapt, infer

OUT = fit.data.env.DATA/'strait41_score.json'
SECTIONS = dict(level=slice(3), four=slice(3, 6), eight=slice(6, 9), change=slice(3, 9),
                all=slice(None))


def prior(history: list) -> np.ndarray:
    """Public four-map prior, before seeing any new labels."""
    return np.stack([maps_for(fit.data.env.restore(history[:len(history)-4*t])).mean(1)
                     for t in range(3)])


def fields(maps: np.ndarray, points: np.ndarray, teacher: bool = False) -> np.ndarray:
    """[B,3,100] -> [9,B,16], level and differences with common tie-breaking units."""
    if teacher and maps.dtype.kind != 'i':
        raise ValueError('raw teacher must have integer units')
    base = maps.astype(np.int64 if teacher else np.float64)
    base[:, 1:] = base[:, :1]-base[:, 1:]
    out = np.stack([(base[:, t] @ OPS[s].T)[np.arange(len(maps))[:, None], points]
                    for t, s in fit.data.env.AXES])
    return out if teacher else out/12.


def picks(values: np.ndarray, points: np.ndarray, teacher: bool = False) -> np.ndarray:
    d = values[..., R]-values[..., L]
    tied = np.abs(d) <= (0 if teacher else 1.e-12)
    return np.where(tied, points[:, R] < points[:, L], d > 0)


def maps_for_set(rows: list, device: str, cache: Path) -> tuple:
    """Regenerate all learner predictions using only transcripts, before scoring."""
    report = json.loads(fit.OUT.read_bytes())
    assert fit.provenance() == report['inputs']
    start = perf_counter()
    x = torch.tensor(np.stack([fit.tape.encode(r['history']) for r in rows]), device=device)
    timing = {'encode_seconds': perf_counter()-start}
    for i, r in enumerate(rows):
        np.testing.assert_array_equal(x[i].cpu().numpy(), fit.tape.encode(r['history'], True))
    predictions = {'prior': np.stack([prior(r['history']) for r in rows])}
    for mode in ('static', 'full', 'cut'):
        X = adapt(x, mode)
        for seed in fit.SEEDS:
            key = f'{mode}_{seed}'
            net = fit.load_model(key.replace('cut', 'full'), report['models'], device, cache)
            for orbit in (False, True):
                start = perf_counter()
                y = torch.cat([infer(net, a, orbit) for a in X.split(90)])
                label = key if orbit else key+'_single'
                predictions[label] = y.cpu().numpy().astype(np.float64)
                timing[label] = perf_counter()-start
        predictions[mode] = np.mean([predictions[f'{mode}_{s}'] for s in fit.SEEDS], axis=0)
    current = np.zeros_like(predictions['full'])
    current[:, 0] = predictions['full'][:, 0]
    predictions['now'] = current
    return predictions, timing


def evaluate(rows: list, predictions: dict) -> tuple:
    points = np.array([r['points'] for r in rows])
    target = np.array([r['ownership'] for r in rows], np.int64)
    answers = picks(fields(target, points, True), points, True)
    rng = np.random.default_rng(410928)
    draws = np.vstack([np.ones(120), rng.multinomial(120, np.full(120, 1./120), 2500)])
    arrays, stats = {}, {}
    errors = {}
    for name, maps in predictions.items():
        assert maps.shape == target.shape and np.isfinite(maps).all()
        hits = picks(fields(maps, points), points) == answers
        counts = hits.reshape(9, 120, 360).sum(-1).astype(np.uint16)
        arrays[name+'_scores'] = maps
        arrays[name+'_correct'] = counts
        stats[name] = draws @ counts.T / 43200.
        e = maps-target/1.e6
        d = e[:, :1]-e[:, 1:]
        errors[name] = dict(level=float(np.mean(e**2)), delta=float(np.mean(d**2)),
                            centered=float(np.mean((d-d.mean(-1,keepdims=True))**2)))
    summary = {}
    for part, ix in SECTIONS.items():
        values = {k: v[:, ix].mean(1) for k,v in stats.items()}
        summary[part] = {
            k: dict(accuracy=_interval(v), passed=int((stats[k][0, ix]>=.8).sum()),
                    per_task=stats[k][0, ix].tolist(),
                    full_minus=_interval(values['full']-v),
                    vs_prior=_interval(v-values['prior']))
            for k,v in values.items()}
    a = summary['change']
    gates = {m: a[m]['passed']==6 and a[m]['accuracy'][1]>=.8 for m in ('full','static')}
    gates['history'] = a['static']['full_minus'][1] > 0.
    return dict(scores=summary, errors=errors, gates=gates, ties=int((fields(target,points,True)[...,R]
                               ==fields(target,points,True)[...,L]).sum())), arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--cache', type=Path, default=fit.CACHE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rows = fit.data.load('exam')
    assert len(rows) == 360
    models, times = maps_for_set(rows, args.device, args.cache)
    result, arrays = evaluate(rows, models)
    path = OUT.with_suffix('.npz')
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            assert set(saved.files) == set(arrays)
            for key in arrays:
                np.testing.assert_array_equal(arrays[key], saved[key])
    else:
        np.savez_compressed(path, **arrays)
    sources = [fit.OUT, Path(__file__), *(fit.data.PATH/f'{i}.json' for i in fit.data.STARTS['exam'])]
    result['sources'] = {p.name: fit.digest(p) for p in sources}
    result['arrays'] = fit.digest(path)
    if OUT.exists():
        previous = json.loads(OUT.read_bytes())
        previous.pop('seconds')
        assert previous == result
    else:
        with OUT.open('x') as f:
            json.dump(dict(result, seconds=times), f, indent=1, allow_nan=False)
    print(result['gates'])
    for m in ('prior','static','full','cut','now'):
        print(m, result['scores']['change'][m])


if __name__ == '__main__':
    main()
