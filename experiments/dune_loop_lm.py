"""Live differentiable interventions on the frozen Qwen3-0.6B stack."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from experiments.shoal_loop_views import NULLS
from experiments.sounder_loop_order import Relative, extract, chat
from mqr.studies.relay_feedback import Segment, LAST
from mqr.studies.dune_loop import TEXTS, digest


def prompts(engine: Relative, items: list) -> list[str]:
    return [
        chat(
            engine.tokenizer,
            f'A customer has an appointment. A replacement time is offered.\nCustomer: "{s}"\n'
            'What change, if any, does the customer want? Name the intent in a single word.',
        )
        for s in items
    ]


class Interface:
    """Shape [text,1024]. The control applied to the last residual is a learned vector."""

    def __init__(self):
        assert digest() == '2e2c1b16437f78595837d0f1bed5fef3e46bfe904340ab8b620930f42b58ae6b'
        self.engine = Relative()
        self.base = self.engine.base
        null, _ = self.engine.measure_many(list(NULLS))
        raw, _ = self.engine.measure_many(list(TEXTS))
        values = extract(null, raw).float()
        self.u, self.fixed, self.endpoint = values.unbind(1)
        self.segment = Segment.build(
            self.base, self.engine.tokenizer, prompts(self.engine, list(TEXTS) + list(NULLS)), LAST
        )
        self.tokens = int(self.segment.mask.sum())
        self.pulses = 0
        self.initial = F.normalize(
            torch.randn(
                1024, device='cuda', generator=torch.Generator(device='cuda').manual_seed(28099)
            ),
            dim=0,
        )
        with torch.no_grad():
            null_delta = self.odd(torch.arange(96, 128, device='cuda'), self.initial)
            self.center = null_delta.mean(0)
            basis = torch.linalg.svd((null_delta - self.center).double(), full_matrices=False).Vh[:6]
            self.basis = basis.float()
        print('ready', self.engine.cost, self.tokens, flush=True)

    def odd(self, ids: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        part = self.segment
        delta = 0.045 * part.x[ids].norm(dim=1, keepdim=True) * d
        x = part.forward(self.base, ids.repeat(2), torch.cat((delta, -delta)))
        self.pulses += len(x)
        a, b = x.chunk(2)
        return a - b

    def dynamic(self, ids: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        raw = torch.cat([self.odd(z, d) for z in ids.split(16)])
        centered = raw - self.center
        return F.normalize(centered - (centered @ self.basis.T) @ self.basis, dim=1)


def boot() -> Interface:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.83)
    return Interface()
