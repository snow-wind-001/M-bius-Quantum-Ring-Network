"""Exploratory local-transition SFT. At inference the entire original history stays visible."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.buoyant_loop_lora import Engine, boot
from experiments.buoyant_loop_corrections import free_run, make_exam, compact, describe
from mqr.studies.buoyant_loop import Episodes, cards, paid, copy_teacher, OUT as FIRST

PLAN = FIRST.parents[1] / 'buoyant_loop_slot_plan.md'
OUT = FIRST.with_name('buoyant_loop_slot.json')


def local() -> Episodes:
    ids = sorted(set(paid().message[0, :64, 0].tolist()))
    rows = [(a, [i] + [0] * 7, [b] + [0] * 7, 1, -1) for i in ids for a in range(3) for b in range(3)]
    return Episodes(*(torch.tensor([[r[j] for r in rows]]) for j in range(5)))


def run(model: Engine) -> dict:
    model.reset()
    training = local()
    trial = make_exam(model)
    target = copy_teacher('live', training)[:, 0].cuda()
    model.prepare('single', [model.record(c) for c in cards(training)])
    with torch.no_grad():
        anchors = model.final(model.cache['anchor'], full=True).softmax(-1)
        blind = model.final(model.cache['blind'], full=True)
    rng = np.random.default_rng(27013)
    opt = torch.optim.AdamW(model.variables, lr=0.0008)
    begin = perf_counter()
    losses = []
    for i in range(12):
        order = rng.permutation(288)
        for j in range(18):
            subset = order[16 * j : 16 * (j + 1)]
            batch = [model.cache['single'][k] for k in subset]
            a = (18 * i + j) % 16
            opt.zero_grad(set_to_none=True)
            lp = model.final(batch + [model.cache['anchor'][a]]).log_softmax(-1)
            loss = -(lp[:-1, model.answers] * target[subset]).sum(-1).mean() + F.kl_div(
                lp[-1], anchors[a], reduction='sum'
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.variables, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
    result = dict(
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        labels=288,
        losses=losses,
        seconds=perf_counter() - begin,
    )
    for key, rows in trial.items():
        v = free_run(model, rows, True)
        ok = np.array(v['hits'])
        v['metrics'] = compact(ok) if key == 'exam' else describe(ok, key)
        result[key] = v
        print(key, v['metrics'], flush=True)
    with torch.no_grad():
        after = model.final(model.cache['blind'], full=True)
        result['lang'] = dict(
            changes=int((blind.argmax(-1) != after.argmax(-1)).sum()),
            mean_kl=float(F.kl_div(after.log_softmax(-1), blind.softmax(-1), reduction='batchmean')),
        )
    model.reset()
    OUT.write_text(json.dumps(result, allow_nan=False) + '\n')
    return result


if __name__ == '__main__':
    run(boot())
