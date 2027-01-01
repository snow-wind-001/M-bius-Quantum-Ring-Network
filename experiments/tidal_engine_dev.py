"""Build and compare demonstration priors before collecting the prospective cohort."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch
from torch import nn

from experiments.dune_engine import DATA, ROOT, answer, digest, menu
from experiments.reef_engine_dev import FILES, save
from experiments.reef_engine import OUT as LAST
from experiments.fjord_engine import PRIOR, SEEDS, contract, draw
from mqr.studies.fjord_engine import bisectors
from mqr.studies.tidal_engine import Delay, GoBoard, logits, masses, prior, public, require

PLAN = ROOT / 'analysis/tidal_engine_plan.md'
LOCK = 'a93a6886dcc3636c1323e8c879c9099e9247f480465e6d335d128f51fbeb85b4'
OUT = DATA / 'tidal_engine_dev.json'
KINDS = ('point', 'bit', 'board')
TEMP = (.5, .75, 1., 1.5, 2.)


def old():
    rows = contract()['rows']
    for seed in SEEDS:
        for j, ref in enumerate(rows[str(seed)]['history']):
            phase, k = divmod(j, 16)
            b, d, r = draw(seed * 1000 + phase * 100 + k, phase)
            yield b, d, menu(b, r, 2), ref


def inputs() -> tuple:
    data = []
    for b, d, pair, ref in old():
        x, legal, _ = public(b, d, pair)
        vote = bisectors(np.array([pair]))[0]
        require(legal[ref], 'reference')
        data.append((x, legal, ref, vote == vote[ref]))
    require(len(data) == 1024, 'training size')
    return tuple(torch.tensor(np.stack(row)) for row in zip(*data))


def muted(x: np.ndarray) -> np.ndarray:
    """Remove the ring-derived channels, including their phase product."""
    x = x.copy()
    x[..., 19:23] = 0.
    x[..., 72] = 0.
    x[..., -12:-2] = 0.
    return x


def fit(kind: str, data: tuple, seed: int = 307812) -> tuple:
    """Fit one reproducible CPU map. No score-based checkpoint selection."""
    x, legal, ref, half = data
    if kind == 'board':
        x = torch.tensor(muted(x.numpy()))
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[-1], 48), nn.SiLU(), nn.Linear(48, 16),
                          nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
    curve = []
    for epoch in range(30):
        for ix in torch.randperm(1024).split(64):
            field = model(x[ix]).squeeze(-1).masked_fill(~legal[ix], -1.e6)
            if kind == 'bit':
                region = field.masked_fill(~half[ix], -1.e6)
                loss = (field.logsumexp(1) - region.logsumexp(1)).mean()
            else:
                loss = nn.functional.cross_entropy(field, ref[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch + 1) % 5 == 0:
            curve.append(float(loss.detach()))
    weights = [p.detach().numpy().copy() for p in model.parameters()]
    return curve, weights


def score(weights: list) -> dict:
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
            fields = [logits(muted(x) if method == 'board' else x, w)
                      for method, w in zip(KINDS, weights, strict=True)]
            rows.append((y, [[masses(field, pair, legal, t) for t in TEMP]
                             for field in [*fields, geo, .5 * (fields[0] + geo)]]))
    y, preds = (np.stack(t) for t in zip(*rows))
    return {k: ((preds[y[:, k] >= 0, :, :, k] > 0) ==
                y[y[:, k] >= 0, None, None, k]).mean(0).tolist() for k in (0, 1)}


def main() -> None:
    require(digest(PLAN) == LOCK, 'plan')
    torch.set_num_threads(1)
    start = perf_counter()
    ds = inputs()
    print('training shape', ds[0].shape, perf_counter() - start, flush=True)
    result = dict(plan=LOCK, archives={p.name:digest(p) for p in (*FILES, LAST, PRIOR)},
                  source_payments=1024, epochs=30, temperature=TEMP, fits={})
    weights = []
    for name in KINDS:
        curve, w = fit(name, ds)
        print(name, curve, perf_counter() - start, flush=True)
        weights.append(w)
        result['fits'][name] = dict(loss_last_batches=curve, weights=[p.tolist() for p in w])
    result['accuracy'] = score(weights)
    save(OUT, result)
    print(result['accuracy'], 'seconds', perf_counter() - start)


if __name__ == '__main__':
    main()
