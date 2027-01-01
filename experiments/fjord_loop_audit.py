"""Check the complete GPU loss derivative and diagnose the posterior on disjoint wordings."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from analysis.sail_summary import paired
from experiments.delta_loop import SEEDS, ROOT, digest
from experiments.fjord_loop import OUT as STUDY
from experiments.fjord_loop_stream import heldout, user, secret
from experiments.fjord_loop_text import load
from mqr.studies.fjord_loop import Loop, START

OUT = ROOT / 'analysis/results/fjord_loop_audit.json'


def gradient_check(result: dict) -> dict:
    """Real online gradients at steps 1, 16, 32 and 64, simultaneous centered perturbations."""
    start = perf_counter()
    students = [user(seed) for seed in SEEDS[:4]]
    rows = result['runs']['live']['train']['rows']
    checks = [(j, t) for j in range(4) for t in (0, 15, 31, 63)]
    lang, _, _ = load()

    def array(a):
        return torch.as_tensor(np.asarray(a), device='cuda')

    x = array([students[j].mail[i] for j, i in checks])
    cue = array([students[j].cues[i] for j, i in checks])
    theta = array([rows[i - 1]['theta'][j] if i else START for j, i in checks]).float()
    evidence = array([rows[i]['evidence'][j] for j, i in checks])
    true = array([rows[i]['grad'][j] for j, i in checks]).float()
    pred = array([rows[i]['picks'][j] for j, i in checks])
    n, d = theta.shape
    model = Loop(n).to('cuda')
    with torch.no_grad():
        model.theta.copy_(theta)
    logits, states = model(lang, torch.arange(n, device=x.device), x, cue, 'live')
    (grad,) = torch.autograd.grad(F.softplus(-evidence * logits).sum(), model.theta)
    with torch.no_grad():
        delta = 0.0015
        stair = torch.eye(d, device=x.device) * delta
        p = torch.cat((stair, -stair), 0)
        net = Loop(n * 2 * d).to('cuda')
        net.theta.copy_((theta[:, None] + p).reshape(-1, d))
        z, _ = net(
            lang,
            torch.arange(n * 2 * d, device=x.device),
            x.repeat_interleave(2 * d, 0),
            cue.repeat_interleave(2 * d, 0),
            'live',
        )
        plus, minus = F.softplus(-evidence[:, None] * z.reshape(n, -1)).chunk(2, 1)
        check = (plus - minus) / (2 * delta)
        rel = float((check - grad).norm() / grad.norm())
        return dict(
            steps=checks,
            recorded=true.tolist(),
            numerical=check.tolist(),
            delta=delta,
            replay=float((grad - true).abs().max()),
            changed=int(((logits > 0) != pred).sum()),
            relative=rel,
            by_param=(check - grad).abs().amax(0).tolist(),
            seconds=perf_counter() - start,
            peak=torch.cuda.max_memory_allocated(),
        )


def decision(table: dict) -> np.ndarray:
    return np.stack(
        [np.unpackbits(np.frombuffer(bytes.fromhex(row), np.uint8)) for row in table['decision']]
    ).reshape(len(SEEDS), 128, 2)


def diagnostics(data: dict) -> dict:
    runs = data['runs']
    records = runs['live']['train']['rows']
    old = np.asarray([e['route'] for e in runs['live']['train']['old']])
    theta = np.asarray([e['theta'] for e in records])
    hits = np.asarray([e['hits'] for e in records]) / 32.0
    learn = np.array([e['step'] for e in records])
    deriv = {k: np.array([a['derivative'][k] for a in records]) for k in records[0]['derivative']}
    per_stage = np.mean(hits.reshape(4, 16, -1), axis=1)
    masks = np.array([secret(seed) for seed in SEEDS])
    epochs = [0, 1, 3, 7, 15, 31, 47, 63]
    meta = dict(
        paid=len(SEEDS) * len(records),
        informative=int(np.count_nonzero([v['evidence'] for v in records])),
        steps=int((learn > 0).sum()),
        mean_step=learn.mean(),
        norm=np.linalg.norm(theta[-1] - np.array(START), axis=1).mean(),
        gradient_nonzero={k: int((abs(v) > 1.0e-9).sum()) for k, v in deriv.items()},
        mean_abs_grad=np.abs(np.array([v['grad'] for v in records])).mean((0, 1)).tolist(),
        stage_prequential=per_stage.mean(1).tolist(),
        private_flip_count=int(masks.sum()),
        learned_private_at={i + 1: int(((theta[i, :, 4] < 0) == masks).sum()) for i in epochs},
        old=old.mean(1).tolist(),
        old80=(old >= 0.8).sum(1).tolist(),
        old_max_drop=(old[1:] - np.minimum.accumulate(old[:0:-1], axis=0)[::-1]).max(0).mean(),
    )
    # Two final queries per cell. The classification below is evaluator-only.
    mask_types = []
    roles = []
    goals = []
    for seed in SEEDS:
        x, cue, target = heldout(seed, 2)
        rows = np.arange(len(cue))
        dense = ((x[..., 0] % 2 == 0).sum(-1) == 8).astype(int)
        mask_types.append(2 * dense[rows, 0, cue[:, 0]] + dense[rows, 1, target[:, 3]])
        goals.append(np.stack((target[:, 1], 1 - target[:, 1]), 1))
        roles.append(cue[:, 1] // 4)
    bucket = np.stack(mask_types)
    families = np.stack(roles)
    y = np.stack(goals)
    live = decision(runs['live']['new'])
    for name, item in runs.items():
        n = decision(item['new'])
        meta[name] = dict(
            disagreements=int((live != n).sum()),
            live_wins=int(((live == y) & (live != n)).sum()),
            route_by_density=[float((n == y)[bucket == j].mean()) for j in range(4)],
            route_by_first_template=[float((n == y)[families == j].mean()) for j in range(6)],
            route_delta=paired(np.mean(live == y, axis=(1, 2)) - np.mean(n == y, axis=(1, 2))),
        )
    return meta


def main() -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.81)
    data = json.loads(STUDY.read_text())
    out = dict(
        source=digest(STUDY.read_bytes()),
        diagnostics=diagnostics(data),
        derivatives=gradient_check(data),
    )
    OUT.write_text(json.dumps(out, allow_nan=False, indent=1) + '\n')
    print(out['derivatives']['relative'], out['derivatives']['replay'])


if __name__ == '__main__':
    main()
