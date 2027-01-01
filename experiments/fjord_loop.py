"""E22 genuine language read-write-read gradients from a single judged Go action."""

from __future__ import annotations

import json
from multiprocessing import Pool
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from analysis.sail_summary import paired
from experiments.delta_loop import ROOT, SEEDS, digest
from experiments.fjord_loop_stream import PLAN, heldout, user, verify, secret
from experiments.fjord_loop_text import load
from mqr.studies.fjord_loop import Loop, START, RATE

OUT = ROOT / 'analysis/results/fjord_loop.json'
TRAIN = ('live', 'direct', 'fixed', 'blind', 'lock')
CONTROLS = ('direct', 'fixed', 'first', 'second', 'blind', 'plain', 'lock', 'reset')


def panel(students: list, offset: int, small: bool = False) -> tuple:
    data = [heldout(s.seed, offset) for s in students]
    mail, cue, label = (np.stack(v) for v in zip(*data))
    if small:
        # Sixteen cells from a fixed, independent old scene per student.
        mail, cue, label = mail[:, :16], cue[:, :16], label[:, :16]
    return (
        torch.as_tensor(mail.reshape(-1, 2, 2, 16, 2), device='cuda'),
        torch.as_tensor(cue.reshape(-1, 3), device='cuda'),
        label,
        np.stack([s.test for s in students]),
    )


def compact(a: np.ndarray) -> list:
    return [np.packbits(v).tobytes().hex() for v in a]


@torch.no_grad()
def assess(net: Loop, text, mode: str, test: tuple) -> dict:
    start = perf_counter()
    mail, cue, label, games = test
    n, k = label.shape[:2]
    slot, y, hard, source = label.transpose(2, 0, 1)
    goal = np.stack((y, 1 - y), 2)
    idx = torch.arange(n, device=mail.device).repeat_interleave(k)
    logits, state = net(text, idx, mail, cue, mode, True)
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Invalid exam logits')
    decision = (logits > 0).long().cpu().numpy().reshape(n, k, 2)
    ok = decision == goal
    dims = (1, 2)
    chosen = games[np.arange(n)[:, None, None], slot[..., None], 0, decision]
    answer = games[np.arange(n)[:, None, None], slot[..., None], 1, goal]
    begin = state['z'].cpu().numpy().reshape(n, k)
    hard = hard.astype(bool)

    def hard_only(correct: np.ndarray) -> list:
        return ((correct * hard[:, :, None]).sum(dims) / (2 * hard.sum(1))).tolist()

    return dict(
        hit=(chosen == answer).mean((1, 2, 3)).tolist(),
        route=ok.mean(dims).tolist(),
        hard=hard_only(ok),
        final_pair=ok.all(2).mean(1).tolist(),
        bridge=((begin < 0) == source).mean(1).tolist(),
        bridge_pair=hard_only(ok & ok[:, np.arange(k) ^ 4]),
        decision=compact(decision),
        target=compact(goal),
        g1=float(state['g1'].abs().mean()),
        g2=float(state['g2'].abs().mean()),
        seconds=perf_counter() - start,
    )


def train(net: Loop, text, mode: str, students: list, previous: list, old: tuple) -> dict:
    start = perf_counter()
    n = len(students)
    idx = torch.arange(n, device='cuda')
    x = torch.as_tensor(np.stack([s.mail for s in students]), device='cuda')
    q = torch.as_tensor(np.stack([s.cues for s in students]), device='cuda')
    rows = []
    check = []
    for i in range(64):
        if mode == 'live' and i % 16 == 0:
            check.append(assess(net, text, mode, old))
        logits, state = net(text, idx, x[:, i], q[:, i], mode)
        picks = (logits > 0).long().tolist()
        receipts = [s.trials[i].submit(picks[j]) for j, s in enumerate(students)]
        evidence, bit, hits = zip(*receipts)
        if any(previous[j][i] not in (None, y) for j, y in enumerate(evidence)):
            raise ArithmeticError('Replay mismatch')
        target = torch.tensor(evidence, device='cuda')
        loss = F.softplus(-target * logits)
        keys = ['h', 'g1', 'back', 'z', 'y', 'g2'] if mode == 'live' else []
        grad, *details = torch.autograd.grad(loss.sum(), [net.theta] + [state[k] for k in keys])
        step = net.step(grad, target != 0)
        rows.append(
            dict(
                picks=picks,
                bit=bit,
                evidence=evidence,
                hits=hits,
                loss=loss.detach().tolist(),
                derivative={k: v.tolist() for k, v in zip(keys, details)},
                grad=grad.tolist(),
                gain=state['g1'].detach().tolist(),
                response=state['back'].detach().tolist(),
                g2=state['g2'].detach().tolist(),
                mix=state['mix2'].detach().tolist(),
                theta=net.theta.detach().tolist(),
                step=step.tolist(),
            )
        )
        if (i + 1) % 16 == 0:
            print(mode, i + 1, round(perf_counter() - start, 2), flush=True)
    if mode == 'live':
        check.append(assess(net, text, mode, old))
    return dict(
        rows=rows,
        old=check,
        seconds=perf_counter() - start,
        history=net.history.tolist(),
        weight=net.theta.detach().tolist(),
    )


def summarize(runs: dict) -> dict:
    ref = runs['live']['new']
    scores = {}
    for k, v in runs.items():
        rows = v['new']
        s = {
            name: np.mean(rows[name])
            for name in ('hit', 'route', 'hard', 'final_pair', 'bridge', 'bridge_pair')
        }
        for name in ('hit', 'hard'):
            s['live_minus_' + name] = paired(np.subtract(ref[name], rows[name]))
        if 'train' in v:
            records = v['train']['rows']
            s['online'] = np.mean([a['hits'] for a in records]) / 32
            # Mean count per 32-branch transaction, unlike the normalized 'online' rate.
            s['stage'] = np.array([a['hits'] for a in records]).reshape(4, -1).mean(1).tolist()
        scores[k] = s
    return scores


def main() -> None:
    torch.set_num_threads(1)
    start = perf_counter()
    with Pool(2) as pool:
        pending = pool.map_async(user, SEEDS, chunksize=1)
        torch.cuda.set_per_process_memory_fraction(0.81)
        teach, test, meta = load()
        students = pending.get()
    prev = verify(students)
    n = len(students)
    old = panel(students, 1, True)
    fresh = panel(students, 2)
    meta.update(
        streams=[s.manifest for s in students],
        start=START,
        rate=RATE,
        secret=[secret(s.seed) for s in students],
        prep=perf_counter() - start,
    )
    print('ready', meta['prep'], flush=True)
    runs = {}
    anchor = None
    for key in TRAIN:
        net = Loop(n).to('cuda')
        t = train(net, teach, key, students, prev, old)
        new = assess(net, test, key, fresh)
        runs[key] = dict(train=t, new=new)
        if key == 'live':
            anchor = net
        print('exam', key, round(new['seconds'], 1), np.mean(new['hit']), flush=True)
    for key in CONTROLS:
        new = assess(anchor, test, key, fresh)
        runs['live_' + key] = dict(new=new)
        print('exam', key, round(new['seconds'], 1), np.mean(new['hit']), flush=True)
    meta['counts'] = {'teach': teach.count, 'exam': test.count}
    meta.update(peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    results = dict(
        plan=digest(PLAN.read_bytes()),
        meta=meta,
        runs=runs,
        summary=summarize(runs),
        elapsed=perf_counter() - start,
    )
    OUT.write_text(json.dumps(results, allow_nan=False) + '\n')
    print('finished', results['elapsed'])


if __name__ == '__main__':
    main()
