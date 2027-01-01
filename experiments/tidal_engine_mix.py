"""E30. Seed-averaged site scores. Development set is not a new test."""
from __future__ import annotations

import json
from time import perf_counter
import numpy as np
import torch

from experiments.tidal_engine_dev import (
    DATA, FILES, KINDS, LAST, LOCK, OUT as SINGLE, PLAN, TEMP, Delay, GoBoard, answer,
    digest, fit, inputs, logits, masses, muted, prior, public, require, save,
)

MIX = DATA / 'tidal_engine_mix.json'
SEEDS = tuple(range(307812, 307816))


def main() -> None:
    require(digest(PLAN) == LOCK, 'original plan')
    start = perf_counter()
    torch.set_num_threads(1)
    old = json.loads(SINGLE.read_text())
    ds = inputs()
    weights = {}
    for name in KINDS:
        weights[name] = [[np.array(p, np.float32) for p in old['fits'][name]['weights']]]
        for seed in SEEDS[1:]:
            _, w = fit(name, ds, seed)
            weights[name].append(w)
        print(name, perf_counter() - start, flush=True)
    rows = []
    for path in (*FILES, LAST):
        for sample in json.loads(path.read_text())['panels'].values():
            b, d = GoBoard(10), Delay(8)
            for p in sample['history']:
                b.play(p)
                d.push(p)
            pair = sample['pair']
            x, legal, o = public(b, d, pair)
            geo = np.zeros(100)
            geo[legal] = o.x @ prior(o.x.shape[1])
            y = [answer(op, pair, sample['verdict']) for op in (0, 2)]
            fields = [np.mean([logits(muted(x) if k == 'board' else x, w) for w in ws], 0)
                      for k, ws in weights.items()]
            rows.append((y, [[masses(field, pair, legal, t) for t in TEMP]
                             for field in [*fields, geo, .5 * (fields[0] + geo)]]))
    y, preds = (np.stack(t) for t in zip(*rows))
    results = {k: ((preds[y[:, k] >= 0, :, :, k] > 0) ==
                   y[y[:, k] >= 0, None, None, k]).mean(0).tolist() for k in (0, 1)}
    print(results, 'seconds', perf_counter() - start)
    save(MIX, dict(previous=digest(SINGLE), seeds=SEEDS, scores=results,
                   weights={k:[[a.tolist() for a in w] for w in ws]
                            for k, ws in weights.items()}))


if __name__ == '__main__':
    main()
