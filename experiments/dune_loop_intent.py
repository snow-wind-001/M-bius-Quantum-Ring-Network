"""E28B explicit intent views, same paid streams and a second held-out wording set."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter
import gc

import torch
from torch.nn import functional as F

from experiments.dune_loop_lm import Interface, Relative, prompts, Segment, LAST, chat, extract, NULLS
from experiments.dune_loop_train import Model, METHODS, SEEDS
from experiments.shoal_loop_views import calibration, directions, pool
from mqr.studies.dune_loop_intent import OUT, PLAN, replace_test, signature

VIEWS = (
    'An alternative appointment is offered to a customer. The customer replies: "{q}"\n'
    'What do they finally want: keep the original time, change the time, the earlier time or the later time?',
    '客户收到一个调整预约时间的建议，回答：“{q}”\n请判断最后的真实要求。只写保持、换约、取早或取晚。',
    'Appointment scheduling. Customer says: "{q}"\n'
    'Which intent fits best? Respect corrections and negation. Reply with one verb.',
    '原来已经有预约，又提出一个新选项。客户说：“{q}”\n' '忽略已经撤回的表述，概括最终选择的依据。',
)


@torch.no_grad()
def additional(engine: Relative, items: list[str]) -> tuple[torch.Tensor, int]:
    result = []
    count = 0
    for view in VIEWS:
        blocks = []
        for j in range(0, len(items), 16):
            seq = [chat(engine.tokenizer, view.format(q=q)) for q in items[j : j + 16]]
            data = engine.tokenizer(seq, padding=True, add_special_tokens=False, return_tensors='pt').to(
                'cuda'
            )
            mask = data.attention_mask
            p = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
            h = engine.base(**data, position_ids=p, use_cache=False).last_hidden_state[:, -1]
            count += int(mask.sum())
            blocks.append(h.clone())
        result.append(torch.cat(blocks))
    all_h = torch.stack(result)
    ref = calibration(all_h[:, :32])
    return pool(directions(all_h[:, 32:], ref)[1]).float(), count


class Focus(Model):
    def representations(self, kind: str, ids: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        if kind not in ('live', 'held'):
            return super().representations(kind, ids, d)
        v = self.delta[ids] if kind == 'held' else self.net.dynamic(ids, d)
        return torch.stack((self.net.u[ids], F.normalize(self.net.endpoint[ids] + 0.35 * v, dim=1)))


def run() -> dict:
    assert signature() == '4cb0a3be193d963948e72045ed3334cc9fe3c013ad65d85a8800e80ae002167a'
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.87)
    t = perf_counter()
    net = Interface.__new__(Interface)
    net.engine = Relative()
    net.base = net.engine.base
    words = replace_test()
    null, _ = net.engine.measure_many(list(NULLS))
    raw, _ = net.engine.measure_many(words)
    net.u, net.fixed, net.endpoint = extract(null, raw).float().unbind(1)
    new, extra = additional(net.engine, list(NULLS) + words)
    net.u = F.normalize(net.u + 1.5 * new, dim=1)
    net.segment = Segment.build(
        net.base, net.engine.tokenizer, prompts(net.engine, words + list(NULLS)), LAST
    )
    net.tokens = int(net.segment.mask.sum())
    net.pulses = 0
    net.initial = F.normalize(
        torch.randn(1024, device='cuda', generator=torch.Generator(device='cuda').manual_seed(28099)),
        dim=0,
    )
    with torch.no_grad():
        sample = net.odd(torch.arange(96, 128, device='cuda'), net.initial)
        net.center = sample.mean(0)
        net.basis = torch.linalg.svd((sample - net.center).double(), full_matrices=False).Vh[:6].float()
    learner = Focus(net)
    groups = {}
    ready = perf_counter()
    for method in METHODS:
        groups[method] = []
        for seed in SEEDS:
            row = learner.trial(method, seed, {})
            groups[method].append(row)
            if method == 'live':
                print(method, seed, round(perf_counter() - ready, 2), flush=True)
    record = dict(
        arms=groups,
        plan=sha256(PLAN.read_bytes()).hexdigest(),
        signature=signature(),
        cost=net.engine.cost,
        tokens=net.tokens,
        pulses=net.pulses,
        additional_tokens=extra,
        start=ready - t,
        seconds=perf_counter() - ready,
    )
    OUT.write_text(json.dumps(record, allow_nan=False) + '\n')
    return record


if __name__ == '__main__':
    run()
