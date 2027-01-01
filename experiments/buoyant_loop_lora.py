"""Qwen3-0.6B native late-block LoRA. No imported recurrent student at inference."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from experiments.bridge_qwen import DEFAULT_MODEL
from experiments.relay_consolidate import chat
from experiments.shoal_loop_views import NULLS
from mqr.studies.buoyant_loop import PROBES, Card, WORDS, cards, paid, challenges, synthetic, simulator

START = 24
RANK = 8


class Delta(nn.Module):
    """Rank-eight affine correction, both factors trained. Initial operator is exactly zero."""

    def __init__(self, linear: nn.Linear, rank: int = RANK):
        super().__init__()
        self.linear = linear
        self.a = nn.Parameter(
            torch.randn(rank, linear.in_features, device=linear.weight.device) / linear.in_features**0.5
        )
        self.b = nn.Parameter(torch.zeros(linear.out_features, rank, device=linear.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + F.linear(F.linear(x, self.a.to(x)), self.b.to(x))


@dataclass
class Example:
    ids: list[int]
    ends: list[int]
    x: torch.Tensor | None = None


class Engine:
    def __init__(self):
        from transformers import AutoTokenizer, Qwen3ForCausalLM

        torch.manual_seed(27001)
        self.model = (
            Qwen3ForCausalLM.from_pretrained(
                DEFAULT_MODEL,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.bfloat16,
                attn_implementation='sdpa',
            )
            .eval()
            .requires_grad_(False)
            .cuda()
        )
        self.tok = AutoTokenizer.from_pretrained(
            DEFAULT_MODEL, local_files_only=True, trust_remote_code=False
        )
        self.base = self.model.model
        self.variables = []
        for block in self.base.layers[START:]:
            for field in ('q_proj', 'v_proj'):
                adapter = Delta(getattr(block.self_attn, field))
                setattr(block.self_attn, field, adapter)
                self.variables.extend([adapter.a, adapter.b])
        self.init = [v.detach().clone() for v in self.variables]
        self.answers = [self.token(' ' + c)[0] for c in 'ABC']
        if not all(
            self.token('Current slot is ' + c) == self.token('Current slot is') + [i]
            for c, i in zip('ABC', self.answers)
        ):
            raise ValueError('Inconsistent labels')
        self.cache = {}
        self.stats = {}
        self.cardsets = {}

    def token(self, s: str) -> list[int]:
        return self.tok.encode(s, add_special_tokens=False)

    def record(self, row: Card) -> Example:
        chunks = row.chunks()
        ids = self.token(chunks[0])
        ends = []
        for s in chunks[1:]:
            ids.extend(self.token(s))
            ends.append(len(ids) - 1)
        if ids != self.token(''.join(chunks)):
            raise ValueError('Broken chunk boundary')
        return Example(ids, ends)

    @torch.no_grad()
    def reset(self) -> None:
        for v, x in zip(self.variables, self.init, strict=True):
            v.copy_(x)

    @staticmethod
    def tokens(rows: list[Example]) -> torch.Tensor:
        n = max(len(row.ids) for row in rows)
        return torch.tensor([r.ids + [0] * (n - len(r.ids)) for r in rows], device='cuda')

    def blocks(self, h: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        # All storage uses right padding, never visible to any causal prediction.
        pos = torch.arange(h.shape[1], device=h.device)[None]
        rope = self.base.rotary_emb(h, pos)
        for j in range(start, stop):
            h = self.base.layers[j](h, position_ids=pos, position_embeddings=rope, use_cache=False)
        return h

    @torch.no_grad()
    def prepare(self, name: str, rows: list[Example]) -> None:
        begin = perf_counter()
        self.cache[name] = rows
        ranked = sorted(rows, key=lambda r: len(r.ids))
        for i in range(0, len(ranked), 24):
            batch = ranked[i : i + 24]
            h = self.blocks(self.base.embed_tokens(self.tokens(batch)), 0, START).cpu()
            for j, r in enumerate(batch):
                r.x = h[j, : len(r.ids)].clone()
        self.stats[name] = dict(
            rows=len(rows),
            tokens=sum(len(r.ids) for r in rows),
            max_tokens=max(len(r.ids) for r in rows),
            seconds=perf_counter() - begin,
        )
        print(name, self.stats[name], flush=True)

    def prepare_all(self) -> None:
        self.cardsets = dict(
            paid=cards(paid()),
            mix=cards(synthetic()),
            old=challenges(True),
            fresh=challenges(False),
            exam=cards(simulator(False, WORDS, (), 26407)),
        )
        for name, data in self.cardsets.items():
            self.prepare(name, [self.record(r) for r in data])
        for name, values in [('anchor', NULLS[::2][:8] + NULLS[1::2][:8]), ('blind', PROBES)]:
            cases = [Example((ids := self.token(chat(self.tok, s))), [len(ids) - 1]) for s in values]
            self.prepare(name, cases)
        print('cache ready', self.peak, flush=True)

    def compute(
        self, rows: list[Example], i: list[int], j: list[int], full: bool = False
    ) -> torch.Tensor:
        if full:
            h = self.base(self.tokens(rows), use_cache=False).last_hidden_state
        else:
            x = nn.utils.rnn.pad_sequence([r.x for r in rows], batch_first=True).cuda()
            h = self.base.norm(self.blocks(x, START, len(self.base.layers)))
        return self.model.lm_head(h[i, j]).float()

    def final(self, rows: list[Example], full: bool = False) -> torch.Tensor:
        return self.compute(rows, list(range(len(rows))), [r.ends[-1] for r in rows], full)

    @property
    def peak(self) -> int:
        return torch.cuda.max_memory_allocated()


def boot() -> Engine:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.595)
    begin = perf_counter()
    engine = Engine()
    engine.stats['init'] = perf_counter() - begin
    engine.prepare_all()
    return engine
