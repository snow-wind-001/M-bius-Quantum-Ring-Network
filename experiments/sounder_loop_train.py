"""E26 weakly supervised online adaptation with a fixed instruction test suite."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from mqr.studies.sounder_loop import (
    BLOCK,
    LABELS,
    SEEDS,
    Evidence,
    Episodes,
    gates,
    initial,
    predict,
    retrieve,
    simulator,
    summary,
)
from mqr.studies.sounder_loop_text import OUT as QWEN, PLAN

OUT = QWEN.with_name('sounder_loop_train.json')
UPDATE = PLAN.with_name('sounder_loop_update_plan.md')


def compare(delta: np.ndarray) -> dict:
    samples = np.random.default_rng(26237).integers(0, len(delta), (10000, len(delta)))
    return dict(
        mean=float(delta.mean()), bounds=np.quantile(delta[samples].mean(1), [0.025, 0.975]).tolist()
    )


def report(probs: torch.Tensor, items: Episodes) -> dict:
    scores = summary(probs, items)
    return dict(
        means={k: float(v.mean()) for k, v in scores.items()},
        students={k: v.tolist() for k, v in scores.items()},
    )


def run(data: Evidence, training: Episodes, held: Episodes, kind: str) -> tuple:
    n = len(SEEDS)
    frozen = kind in ('rules', 'last')
    w = initial(n, kind).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.05)
    curve = {}
    loss = []
    steps = []
    online = []
    elapsed = 0.0
    testing = 0.0
    original = w.detach().clone()
    for i in range(0, LABELS + BLOCK, BLOCK):
        if i in (0, 32, 64, LABELS):
            start = perf_counter()
            with torch.no_grad():
                curve[i] = report(predict(gates(data, w, kind), held), held)
            testing += perf_counter() - start
        if i == LABELS:
            break
        start = perf_counter()
        batch = training.subset(slice(i, i + BLOCK))
        opt.zero_grad(set_to_none=True)
        prob = predict(gates(data, w, kind), batch)
        # Commit all choices before the current block of labels.
        answers = prob.detach().argmax(-1)
        online.append(answers == batch.target)
        if not frozen:
            ll = prob.gather(-1, batch.target[..., None]).squeeze(-1).clamp_min(1.0e-12).log()
            before = w.detach().clone()
            objective = -ll.mean(-1)
            loss.append(objective.detach().tolist())
            objective.sum().backward()
            assert torch.isfinite(w.grad).all()
            w.grad.div_(w.grad.norm(dim=-1, keepdim=True).clamp_min(1.0))
            opt.step()
            steps.append((w.detach() - before).norm(dim=1).tolist())
        elapsed += perf_counter() - start
    hits = torch.cat(online, dim=1)
    path = [np.array(v['students']['natural']) for v in curve.values()]
    reached = np.array(path) >= 0.8
    n80 = [next((i for i, h in zip(curve, track, strict=True) if h), None) for track in reached.T]
    result = dict(
        final=curve[LABELS],
        curve=curve,
        online=hits.int().tolist(),
        online_mean=hits.double().mean().item(),
        attempts=len(steps),
        steps=steps,
        loss=loss,
        parameters=0 if frozen else w.size(1),
        displacement=float((w.detach() - original).norm(dim=-1).mean()),
        weights=None if frozen else w.detach().tolist(),
        seconds=elapsed,
        evaluation_seconds=testing,
        n80=n80,
    )
    return result, w.detach()


def experiment() -> dict:
    data = Evidence.load()
    train = simulator(True)
    test = simulator(False)
    runs = {}
    student = None
    for method in ('live', 'end', 'cut', 'ordered', 'rules', 'last'):
        runs[method], w = run(data, train, test, method)
        if method == 'live':
            student = w
        res = runs[method]
        print(
            method,
            round(res['online_mean'], 4),
            {k: round(v, 4) for k, v in res['final']['means'].items()},
            flush=True,
        )
    start = perf_counter()
    knn = retrieve(data, train, test)
    runs['retrieve'] = dict(final=report(knn, test), evaluation_seconds=perf_counter() - start)
    print('retrieve', runs['retrieve']['final']['means'], flush=True)
    bank = gates(data, student, 'live')
    pred = predict(bank, test)
    for name, kind, ring, reset in (
        ('stop', 'live', True, False),
        ('replace_end', 'end', True, False),
        ('replace_cut', 'cut', True, False),
        ('ordinary', 'live', False, False),
        ('reset', 'live', True, True),
    ):
        w = student if name != 'stop' else torch.zeros_like(student)
        p = predict(gates(data, w, kind), test, ring=ring, reset=reset)
        runs[name] = dict(
            final=report(p, test),
            max_delta=float((pred - p).abs().max()),
            changed=float((pred.argmax(-1) != p.argmax(-1)).double().mean()),
        )
        print(
            name,
            round(runs[name]['final']['means']['natural'], 4),
            round(runs[name]['final']['means']['quartet'], 4),
        )
    scores = runs['live']['final']['students']
    pair = {
        m: {k: compare(np.array(scores[k]) - r['final']['students'][k]) for k in scores}
        for m, r in runs.items()
        if m != 'live'
    }
    return dict(
        seeds=SEEDS,
        torch=str(torch.__version__),
        runs=runs,
        live_minus=pair,
        sources={f.name: sha256(f.read_bytes()).hexdigest() for f in (QWEN, PLAN, UPDATE)},
    )


if __name__ == '__main__':
    torch.set_num_threads(1)
    t = perf_counter()
    result = experiment()
    result['seconds'] = perf_counter() - t
    OUT.write_text(json.dumps(result, allow_nan=False) + '\n')
    print(result['seconds'])
