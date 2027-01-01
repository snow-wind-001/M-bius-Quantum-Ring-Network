"""Post hoc endpoint checkpoint diagnostics at every purchased label, with no parameter selection."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.delta_loop import ROOT, SEEDS, digest
from experiments.fjord_loop import OUT as MAIN
from experiments.fjord_loop_stream import heldout
from experiments.fjord_loop_audit import decision
from mqr.studies.fjord_loop import Loop, START

OUT = ROOT / 'analysis/results/fjord_loop_budget.json'
PLAN = ROOT / 'analysis/fjord_loop_budget_plan.md'


class Endpoint:
    def __init__(self, meta):
        raw = torch.tensor(meta['raw'])
        self.header = (raw[2:] / torch.where(raw[2:] >= 0, raw[0], -raw[1])).clamp(-1, 1)
        self.scores = torch.tensor(meta['direct'])

    def response(self, q, t, mode):
        if mode != 'direct':
            raise ValueError('This diagnostic only reproduces endpoint responses')
        return self.scores[q] * t


@torch.no_grad()
def probe(data: dict) -> dict:
    text = Endpoint(data['meta']['exam'])
    net = Loop(len(SEEDS))
    x, q, info = (torch.tensor(np.stack(a)) for a in zip(*[heldout(s, 2) for s in SEEDS]))
    n, k = x.shape[:2]
    row = torch.arange(n).repeat_interleave(k)
    hard = info[..., 2].bool()
    y = torch.stack((info[..., 1], 1 - info[..., 1]), 2)
    corrupted = x.clone()
    for i, seed in enumerate(SEEDS):
        perm = torch.tensor(np.random.default_rng([seed, 220075]).permutation(12))
        corrupted[i, ..., 0] = perm[x[i, ..., 0]]

    def score(p, mode='all'):
        net.theta.copy_(p)
        query = q.clone()
        box = x if mode != 'shuffled' else corrupted
        if mode == 'order':
            # Retain color-name order only. Both alternative requests reduce to the same cue.
            query[:, :, 1:] %= 2
        logits, _ = net(text, row, box.flatten(0, 1), query.flatten(0, 1), 'direct', pair=True)
        picks = (logits > 0).reshape(n, k, 2)
        if mode == 'order':
            picks[:, :, 1] = picks[:, :, 0]
        ok = (picks == y).float()
        return picks, ok.mean((1, 2)).numpy(), (ok * hard[..., None]).mean((1, 2)).numpy() * 2

    init = torch.tensor(START).expand(n, -1)
    run = data['runs']['direct']
    states = [init] + [torch.tensor(r['theta']) for r in run['train']['rows']]
    curve = []
    difficult = []
    for p in states:
        picks, v, w = score(p)
        curve.append(v)
        difficult.append(w)
    diff = int(np.sum(picks.numpy() != decision(run['new'])))
    curve = np.array(curve)
    success = curve >= 0.8
    first = np.where(success.any(0), success.argmax(0), -1)
    persistent = np.minimum.accumulate(success[::-1], axis=0)[::-1]
    stable = np.where(persistent.any(0), persistent.argmax(0), -1)
    diagnostics = {}
    for mode, omit in [
        ('no_write', range(4)),
        ('no_gain', [5, 6]),
        ('no_private', [4]),
        ('private_only', [0, 1, 2, 3, 5, 6, 7]),
        ('shuffled', []),
        ('order', []),
    ]:
        p = states[-1].clone()
        p[:, omit] = init[:, omit]
        _, v, w = score(p, mode)
        diagnostics[mode] = dict(route=v.tolist(), hard=w.tolist(), delta=paired(curve[-1] - v))
    return dict(
        curve=curve.tolist(),
        hard=np.array(difficult).tolist(),
        first=first.tolist(),
        stable=stable.tolist(),
        cumulative=np.maximum.accumulate(success, axis=0).sum(1).tolist(),
        on_target=success.sum(1).tolist(),
        sustained=persistent.sum(1).tolist(),
        diff=diff,
        diagnostics=diagnostics,
    )


if __name__ == '__main__':
    torch.set_num_threads(1)
    begin = perf_counter()
    out = probe(json.loads(MAIN.read_text()))
    out.update(
        plan=digest(PLAN.read_bytes()), source=digest(MAIN.read_bytes()), seconds=perf_counter() - begin
    )
    OUT.write_text(json.dumps(out, allow_nan=False) + '\n')
    print(out['seconds'], out['diff'])
    for i in (0, 1, 2, 4, 8, 16, 32, 64):
        print(
            i, np.mean(out['curve'][i]), out['cumulative'][i], out['on_target'][i], out['sustained'][i]
        )
    for k, a in out['diagnostics'].items():
        print(k, a['delta'])
