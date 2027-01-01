"""Paired one-step edits teach sensitivity to order; then fine-tune on final outcomes only."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.sounder_loop_train import compare, report
from mqr.studies.sounder_loop import Episodes, MAX, simulator, update_oracle, predict
from mqr.studies.sounder_loop_fresh import CACHE, PLAN, WORDS, texts, digest

SEEDS = tuple(range(26201, 26233))
OUT = CACHE.with_name('sounder_loop_adapt.json')
REG = 0.08
SCALE = 5.0


def keys() -> torch.Tensor:
    data = json.loads(CACHE.read_bytes())
    if data['plan'] != sha256(PLAN.read_bytes()).hexdigest() or data['corpus'] != digest():
        raise ValueError('Corrupted keys')
    return torch.tensor([data['weights'][s] for s in texts()], dtype=torch.float64)


def interventions() -> Episodes:
    """Present both time orders of each teaching expression in randomized paired blocks."""
    lookup = {s: i for i, s in enumerate(texts())}
    streams = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 10000)
        rows = []
        for i in rng.permutation(32):
            op, j = divmod(int(i), 8)
            s = lookup[WORDS[op][j]]
            for a in (0, 2):
                b = 2 - a
                rows.append(
                    (a, [s] + [0] * (MAX - 1), [b] + [0] * (MAX - 1), 1, update_oracle(a, b, op))
                )
        streams.append(rows)
    return Episodes(*(torch.tensor([[r[j] for r in rows] for rows in streams]) for j in range(5)))


def features(x: torch.Tensor, kind: str) -> torch.Tensor:
    u = x[:, 0]
    z = {'live': x[:, 1], 'end': x[:, 2], 'cut': torch.zeros_like(u), 'static': u}
    return torch.stack((u, z[kind]))


def ridge(x: torch.Tensor, rows: Episodes) -> torch.Tensor:
    """Two independent ridge fits with shared regularization on paired switch verdicts."""
    ids = rows.message[:, ::2, 0]
    assert torch.equal(ids, rows.message[:, 1::2, 0])
    y = (rows.target == rows.proposal[:, :, 0]).double() * 2 - 1
    target = torch.stack((y[:, ::2] + y[:, 1::2], y[:, ::2] - y[:, 1::2]), 1) / 2
    # The two columns of target are the symmetric and antisymmetric switch scores.
    design = x[:, ids].transpose(0, 1)
    g = design @ design.mT
    dual = torch.linalg.solve(g + REG * torch.eye(g.shape[-1], dtype=x.dtype), target[..., None])
    return (design.mT @ dual).squeeze(-1)


def bank(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    coeff = (x.unsqueeze(0) @ w[..., None]).squeeze(-1)
    order = torch.arange(3)
    sign = torch.sign(order[:, None] - order[None, :])
    return (SCALE * (coeff[:, 0, :, None, None] + coeff[:, 1, :, None, None] * sign)).sigmoid()


def neighbors(keys: torch.Tensor, rows: Episodes) -> torch.Tensor:
    """Per-order vote using ONLY 64 paid interventions, no operation labels."""
    z = keys[:, 0]
    ids = rows.message[:, ::2, 0]
    labels = (rows.target == rows.proposal[:, :, 0]).double().reshape(len(ids), 32, 2)
    near = (z @ z[ids].mT).argsort(dim=-1, descending=True, stable=True)[..., :3]
    vote = labels[torch.arange(len(ids))[:, None, None], near].mean(2)
    pos = torch.arange(3)
    return torch.where(pos[:, None] > pos[None, :], vote[..., 0, None, None], vote[..., 1, None, None])


def educate(
    x: torch.Tensor, first: Episodes, later: Episodes, test: Episodes, solver=ridge
) -> tuple[dict, torch.Tensor]:
    n = len(first.start)
    w = torch.zeros(n, 2, x.shape[-1], dtype=x.dtype)
    online = []
    evaluation = 0.0
    steps = []
    t0 = perf_counter()
    for i in range(0, 64, 8):
        block = first.subset(slice(i, i + 8))
        action = predict(bank(x, w), block).argmax(-1)
        online.append(action == block.target)
        proposal = solver(x, first.subset(slice(None, i + 8)))
        steps.append((proposal - w).flatten(1).norm(dim=-1).tolist())
        w = proposal
    start = perf_counter()
    checkpoint = report(predict(bank(x, w), test), test)
    evaluation += perf_counter() - start
    w.requires_grad_()
    opt = torch.optim.Adam([w], lr=0.001)
    for i in range(0, 64, 8):
        block = later.subset(slice(i, i + 8))
        opt.zero_grad(set_to_none=True)
        prob = predict(bank(x, w), block)
        online.append(prob.detach().argmax(-1) == block.target)
        objective = (
            -prob.gather(-1, block.target[..., None]).squeeze(-1).clamp_min(1.0e-12).log().mean(1)
        )
        objective.sum().backward()
        before = w.detach().clone()
        w.grad.div_(w.grad.flatten(1).norm(dim=1).clamp_min(1.0)[:, None, None])
        opt.step()
        steps.append((w.detach() - before).flatten(1).norm(dim=-1).tolist())
    train_seconds = perf_counter() - t0 - evaluation
    start = perf_counter()
    w = w.detach()
    results = report(predict(bank(x, w), test), test)
    evaluation += perf_counter() - start
    hits = torch.cat(online, 1)
    return (
        dict(
            stage1=checkpoint,
            final=results,
            steps=steps,
            online=hits.int().tolist(),
            online_mean=hits.double().mean().item(),
            seconds=train_seconds,
            evaluation_seconds=evaluation,
            sample_weights=w[0].tolist(),
        ),
        w,
    )


def experiment() -> dict:
    torch.set_num_threads(1)
    start = perf_counter()
    x = keys()
    first = interventions()
    later = simulator(True, WORDS, SEEDS).subset(slice(0, 64))
    test = simulator(False, WORDS, SEEDS, 26407)
    runs = {}
    live = None
    for kind in ('live', 'end', 'cut', 'static'):
        runs[kind], w = educate(features(x, kind), first, later, test)
        if kind == 'live':
            live = w
        print(
            kind,
            *(
                round(runs[kind][stage]['means'][metric], 4)
                for stage in ('stage1', 'final')
                for metric in ('natural', 'quartet')
            ),
            flush=True,
        )
    for name, g in (
        ('nearest', neighbors(x, first)),
        ('last', torch.ones(len(SEEDS), 64, 3, 3, dtype=x.dtype)),
        ('replace_end', bank(features(x, 'end'), live)),
        ('replace_cut', bank(features(x, 'cut'), live)),
    ):
        runs[name] = dict(final=report(predict(g, test), test))
        print(
            name,
            *(round(runs[name]['final']['means'][metric], 4) for metric in ('natural', 'quartet')),
            flush=True,
        )
    scores = runs['live']['final']['students']
    pair = {
        m: {k: compare(np.array(scores[k]) - r['final']['students'][k]) for k in scores}
        for m, r in runs.items()
        if m != 'live'
    }
    return dict(
        seeds=SEEDS,
        reg=REG,
        scale=SCALE,
        runs=runs,
        live_minus=pair,
        seconds=perf_counter() - start,
        source=sha256(CACHE.read_bytes()).hexdigest(),
    )


if __name__ == '__main__':
    result = experiment()
    OUT.write_text(json.dumps(result, allow_nan=False) + '\n')
    print(result['seconds'])
