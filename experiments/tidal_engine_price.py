"""Frozen demonstration price curve. No use of learner purchases or fresh exam labels to fit."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch
from torch import nn

from experiments import tidal_engine as sim
from experiments.tidal_engine_dev import Delay, GoBoard, inputs, old, save
from experiments.tidal_engine_mix import SEEDS
from experiments.tidal_engine_score import B, interval
from mqr.studies.tidal_engine import DIST, logits, prior, public, require

PLAN = sim.ROOT / 'analysis/tidal_engine_price_plan.md'
LOCK = '6862bf3cda14769755f2b4f01b00d6a6fbbeba04c555cc9a5e15a9d764832a48'
OUT = sim.DATA / 'tidal_engine_price.json'
SIZES = (32, 64, 128, 146, 256, 512)


def subset() -> np.ndarray:
    phase = np.arange(1024) // 16 % 4
    rng = np.random.default_rng(30697)
    return np.stack([rng.permutation(np.flatnonzero(phase == j)) for j in range(4)], 1).ravel()


def train(data: tuple, indices: np.ndarray, seed: int) -> list:
    """Same model and schedule as the full-batch-of-boards prior with a smaller dataset."""
    x, legal, ref = (v[indices] for v in data[:3])
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[-1], 48), nn.SiLU(), nn.Linear(48, 16),
                          nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
    for _ in range(30):
        for ix in torch.randperm(len(x)).split(64):
            field = model(x[ix]).squeeze(-1).masked_fill(~legal[ix], -1.e6)
            loss = nn.functional.cross_entropy(field, ref[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return [p.detach().numpy().copy() for p in model.parameters()]


def classify(x: np.ndarray, legal: np.ndarray, pair: list, ws: list) -> np.ndarray:
    geo = x[:, :73] @ prior(73)
    model = np.mean([logits(x, w) for w in ws], 0) if ws else geo
    z = (model + geo) / 2
    a, b = pair
    side = DIST[a] - DIST[b]
    # Same clipped sign used by the online learner at initialization.
    v = np.logaddexp.reduce(z[legal & (side > 0)] / .75) - np.logaddexp.reduce(
        z[legal & (side < 0)] / .75)
    u = np.array([z[b] - z[a], v])
    return np.where(u == 0, 1 if b < a else -1, u) > 0


def main() -> None:
    require(sim.digest(PLAN) == LOCK, 'plan')
    torch.set_num_threads(1)
    start = perf_counter()
    data, indices = inputs(), subset()
    weights = {'shape':[]}
    for n in SIZES:
        weights[str(n)] = [train(data, indices[:n], seed) for seed in SEEDS]
        print(n, perf_counter() - start, flush=True)
    trained = sim.nets()
    weights.update({'1024':trained['point'], 'onebit':trained['bit']})
    raw = json.loads(sim.OUT.read_text())
    require(raw['inputs'] == sim.inputs(), 'collection')
    hist = {tuple(b.board) for b, *_ in old()}
    rows, y = [], []
    for j in range(sim.N):
        case = raw['panels'][str(j)]
        b, d = GoBoard(10), Delay(8)
        for point in case['history']:
            b.play(point)
            d.push(point)
        require(tuple(b.board) not in hist, 'overlap')
        pair = case['pair']
        x, legal, _ = public(b, d, pair)
        rows.append([classify(x, legal, pair, ws) for ws in weights.values()])
        y.append([sim.answer(q, pair, case['verdict']) for q in (0, 2)])
    y = np.asarray(y)
    correct = np.asarray(rows) == y[:, None, :]
    rng = np.random.default_rng(30715)
    counts = rng.multinomial(sim.N, np.full(sim.N, 1/sim.N), B)
    strict = (y >= 0).astype(float)
    point, reps = [], []
    for k in range(2):
        a = correct[:, :, k].astype(float)
        point.append(a.sum(0) / strict[:, k].sum())
        reps.append((counts @ a) / (counts @ strict[:, k, None]))
    point.append(np.mean(point, 0))
    reps.append(np.mean(reps, 0))

    def report(i, j=None):
        return {label:interval(pt[i] if j is None else pt[i] - pt[j],
                               r[:, i] if j is None else r[:, i] - r[:, j])
                for label, pt, r in zip(('policy', 'distance', 'average'), point, reps, strict=True)}
    scores = {k:report(i) for i,k in enumerate(weights)}
    diff = {k+'_minus_onebit':report(i, -1) for i,k in enumerate(weights) if k != 'onebit'}
    diff.update({k+'_minus_shape':report(i, 0) for i,k in enumerate(weights) if k != 'shape'})
    diff['1024_minus_146'] = report(-2, list(weights).index('146'))
    diff['1024_minus_512'] = report(-2, list(weights).index('512'))
    result = dict(plan=LOCK, archive=sim.digest(sim.OUT), seeds=SEEDS,
                  indices=indices[:max(SIZES)].tolist(), strict=strict.sum(0).tolist(),
                  estimates=scores, diff=diff)
    save(OUT, result)
    print({k:[round(r[0], 4) for r in x.values()] for k,x in scores.items()})
    print(diff['146_minus_onebit'], 'seconds', perf_counter() - start)


if __name__ == '__main__':
    main()
