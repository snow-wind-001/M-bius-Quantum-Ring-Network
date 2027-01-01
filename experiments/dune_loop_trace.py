"""Uncached Qwen replay. Only the predicted token is available for the next control."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import torch
import torch.nn.functional as F

from experiments.dune_loop_lm import boot, prompts, Segment, LAST
from experiments.dune_loop_train import Model, train
from experiments.shoal_loop_views import NULLS
from experiments.sounder_loop_order import extract
from mqr.studies.dune_loop import exams, OUT as RAW, TEXTS, run

OUT = RAW.with_name('dune_loop_trace.json')


@torch.no_grad()
def replay(m: Model) -> dict:
    net = m.net
    w, d, bank = m.replay
    null, _ = net.engine.measure_many(list(NULLS))
    history = []
    initial = net.engine.cost
    start = perf_counter()
    cases = exams()
    tokens = 0
    for name in ('fresh8', 'fresh32'):
        case = cases[name].subset(slice(0, 4))
        cached = run(bank.cpu(), case, True, trace=True).argmax(-1)
        for b in range(4):
            h = torch.eye(3)[case.initial[b]]
            events = []
            for t in range(case.msg.shape[1]):
                msg = int(case.msg[b, t])
                s = TEXTS[msg]
                p = int(case.offer[b, t])
                old = h.roll(-t, -1)
                current = int(old.argmax())
                sign = 1 if p >= current else -1
                raw, _ = net.engine.rows([s])
                u, _, end = extract(null, raw)[0].float()
                seg = Segment.build(net.base, net.engine.tokenizer, prompts(net.engine, [s]), LAST)
                tokens += int(seg.mask.sum())
                shift = 0.045 * seg.x.norm() * sign * d[None]
                # Signed order comes only from the ring's current answer.
                ids = torch.zeros(2, dtype=torch.long, device='cuda')
                a, c = seg.forward(net.base, ids, torch.cat((shift, -shift))).unbind(0)
                centered = a - c - sign * net.center
                odd = F.normalize(centered - centered @ net.basis.T @ net.basis, dim=0)
                v = F.normalize(sign * end + odd, dim=0)
                rate = float(torch.sigmoid(5 * (u @ w[0] + v @ w[1])))
                changed = p if rate > 0.5 else current
                h = (h + (torch.eye(3)[changed] - old).roll(t, -1)).roll(1, -1)
                events.append(
                    dict(
                        msg=msg,
                        p=p,
                        prior=current,
                        sign=sign,
                        score=rate,
                        choice=changed,
                        expected=int(cached[b, t]),
                        error=abs(rate - float(bank[msg, int(sign < 0)])),
                    )
                )
            history.append(dict(name=name, events=events, final=changed, label=int(case.target[b])))
    rows = [e for episode in history for e in episode['events']]
    result = dict(
        source=sha256(RAW.read_bytes()).hexdigest(),
        episodes=history,
        match=sum(r['choice'] == r['expected'] for r in rows),
        rows=len(rows),
        max_error=max(r['error'] for r in rows),
        tokens=tokens + net.engine.cost['tokens'] - initial['tokens'],
        pulses=net.engine.cost['pulses'] - initial['pulses'] + 2 * len(rows),
        seconds=perf_counter() - start,
    )
    OUT.write_text(json.dumps(result, allow_nan=False) + '\n')
    print({k: v for k, v in result.items() if k != 'episodes'})
    return result


if __name__ == '__main__':
    replay(train(boot()))
