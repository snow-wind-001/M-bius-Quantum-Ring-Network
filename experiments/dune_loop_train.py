"""E28, online risk with exact old-score projection. Training never uses a test verdict."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.dune_loop_lm import Interface, boot
from mqr.studies.dune_loop import Batch, OUT, PLAN, SEEDS, TEXTS, digest, exams, run, teaching

METHODS = ('live', 'held', 'endpoint', 'static', 'classic')
SCALE = 5.0


def fit(x: torch.Tensor, y: torch.Tensor, reg: float = 0.08) -> torch.Tensor:
    """Minimum ridge correction for [2,n,1024] features and [2,n] targets."""
    a = x.double()
    gram = a @ a.mT + reg * torch.eye(a.shape[1], dtype=torch.double, device=a.device)
    return (a.mT @ torch.linalg.solve(gram, y.double().unsqueeze(-1))).squeeze(-1).to(x)


def logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    g = (x * w[:, None, :]).sum(-1)
    return SCALE * torch.stack((g[0] + g[1], g[0] - g[1]), 1)


def project(x: torch.Tensor, w: torch.Tensor, old: torch.Tensor) -> tuple[torch.Tensor, float]:
    correction = fit(x, old - (x * w[:, None]).sum(-1), 0.0)
    candidate = w + correction
    err = float(((x * candidate[:, None]).sum(-1) - old).abs().max())
    return candidate, err


def stats(
    g: torch.Tensor, suite: dict, hard: bool = True, reset: bool = False, ring: bool = True
) -> dict:
    result = {}
    for k, task in suite.items():
        probs = run(g, task, hard, ring, reset)
        hit = probs.argmax(-1) == task.target
        if k.startswith('n'):
            result[k] = float(hit.float().mean())
        else:
            a = hit.reshape(-1, 2, 2)
            result[k] = float(a.all(1).all(1).float().mean())
            result[k + '_entry'] = float(a.float().mean())
    result['natural'] = float(np.mean([result['n' + str(n)] for n in (1, 2, 8, 32)]))
    result['quartets'] = float(np.mean([result['fresh' + str(n)] for n in (2, 8, 32)]))
    return result


class Model:
    def __init__(self, net: Interface):
        self.net = net
        self.all = torch.arange(96, device='cuda')
        with torch.no_grad():
            self.delta = net.dynamic(self.all, net.initial)

    def representations(self, kind: str, ids: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        u = self.net.u[ids]
        v = self.net.endpoint[ids]
        if kind == 'live':
            v = F.normalize(v + self.net.dynamic(ids, d), dim=1)
        elif kind == 'held':
            v = F.normalize(v + self.delta[ids], dim=1)
        elif kind == 'static':
            v = u
        elif kind == 'classic':
            v = self.net.fixed[ids]
        elif kind != 'endpoint':
            raise ValueError(kind)
        return torch.stack((u, v))

    def trial(self, kind: str, seed: int, suite: dict) -> dict:
        start = perf_counter()
        net = self.net
        pulses = net.pulses
        first, later = teaching(seed)
        first, later = first.to('cuda'), later.to('cuda')
        old = first.msg[::2, 0]
        assert torch.equal(old, first.msg[1::2, 0])
        y = (first.target == first.offer[:, 0]).float() * 2 - 1
        target = torch.stack((y[::2] + y[1::2], y[::2] - y[1::2])) / 2
        d = net.initial.clone().requires_grad_(kind == 'live')
        with torch.no_grad():
            frozen = self.representations('held' if kind == 'live' else kind, self.all, d)
            w = fit(frozen[:, old], target)
            start_w = w.clone()
            reference = (frozen[:, old] * w[:, None]).sum(-1)
            prior = logits(frozen, w)
            initial = run(prior.sigmoid(), first, True).argmax(-1)
        w.requires_grad_()
        opt = torch.optim.Adam([dict(params=[w], lr=0.01), dict(params=[d], lr=0.001)])
        online = []
        log = []
        for i in range(0, 64, 8):
            task = later.subset(slice(i, i + 8))
            ids, reverse = torch.unique(task.msg, return_inverse=True)
            local = Batch(task.initial, reverse, task.offer, task.target)
            for epoch in range(3):
                opt.zero_grad(set_to_none=True)
                z = self.representations(kind, ids, d)
                score = logits(z, w)
                if epoch == 0:
                    action = run(score.detach().sigmoid(), local, True).argmax(-1)
                    online.extend((action == task.target).int().tolist())
                prob = run(score.sigmoid(), local)
                loss = -prob.gather(1, local.target[:, None]).clamp_min(1e-10).log().mean()
                loss.backward()
                before = w.detach().clone()
                dd = d.detach().clone()
                gw = float(w.grad.norm())
                gd = float(d.grad.norm()) if d.grad is not None else 0.0
                torch.nn.utils.clip_grad_norm_([w, d], 1.0, error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    z_old = self.representations(kind, old, d)
                    candidate, err = project(z_old, w, reference)
                    ok = err < 1e-5 and torch.equal(logits(z_old, candidate) > 0, prior[old] > 0)
                    if ok:
                        w.copy_(candidate)
                    else:
                        w.copy_(before)
                        d.copy_(dd)
                        opt.state.clear()
                    log.append(
                        dict(
                            loss=float(loss.detach()),
                            write_grad=gw,
                            read_grad=gd,
                            write=float((before - w).norm()),
                            read=float((dd - d).norm()),
                            drift=err,
                            ok=ok,
                        )
                    )
        training = perf_counter() - start
        train_pulses = net.pulses - pulses
        with torch.no_grad():
            final = self.representations(kind, self.all, d)
            out = logits(final, w)
            g = out.sigmoid()
            assert torch.equal(run(g, first, True).argmax(-1), initial)
            versions = dict(main=g)
            if kind == 'live':
                versions.update(
                    fixed=logits(frozen, w).sigmoid(),
                    cut_internal=logits(self.representations('endpoint', self.all, d), w).sigmoid(),
                    no_order=out.mean(1, keepdim=True).expand(-1, 2).sigmoid(),
                )
            result = dict(
                seed=seed,
                training=training,
                train_pulses=train_pulses,
                online=online,
                old_ok=int((initial == first.target).sum()),
                probabilities=g.cpu().tolist(),
                prior=prior.sigmoid().cpu().tolist(),
                log=log,
                displacement=[float((w - start_w).norm()), float((d - net.initial).norm())],
            )
            if kind == 'live':
                result['controls'] = {k: v.cpu().tolist() for k, v in versions.items() if k != 'main'}
            if kind == 'live' and seed == SEEDS[0]:
                self.replay = (w.detach().clone(), d.detach().clone(), g.detach().clone())
        return result


def train(net: Interface) -> dict:
    begin = perf_counter()
    m = Model(net)
    runs = {}
    for kind in METHODS:
        rows = []
        for seed in SEEDS:
            t = perf_counter()
            row = m.trial(kind, seed, {})
            rows.append(row)
            if kind == 'live' or seed == SEEDS[0]:
                print(
                    kind,
                    seed,
                    round(perf_counter() - t, 3),
                    row['old_ok'],
                    row['displacement'],
                    max(v['drift'] for v in row['log']),
                    flush=True,
                )
        runs[kind] = rows
    info = dict(
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        corpus=digest(),
        arms=runs,
        seconds=perf_counter() - begin,
        peak=torch.cuda.max_memory_allocated(),
        cost=net.engine.cost,
        tokens=net.tokens,
        pulses=net.pulses,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    OUT.write_text(json.dumps(info, allow_nan=False) + '\n')
    return m


if __name__ == '__main__':
    train(boot())
