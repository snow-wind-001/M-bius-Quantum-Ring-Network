"""Build paired FP32 Qwen3 contexts. Offline only, including all probes."""

from __future__ import annotations

import json
from time import perf_counter

import torch

from experiments.bridge_qwen import DEFAULT_MODEL, load_frozen
from experiments.delta_loop import ROOT, digest
from experiments.estuary_loop_text import prompts
from experiments.fjord_loop_stream import PLAN, STRESS, words
from experiments.jetty_stream import HEADERS
from mqr.studies.delta_loop import Interface


class Text:
    """The LM has no trainable parameters. Each student controls its own pair of responses."""

    @torch.no_grad()
    def __init__(self, model, tokenizer, plan):
        start = perf_counter()
        titles, templates = words(plan)
        commands = tuple(
            w.format(a, b) for w in templates for a, b in (('blue', 'red'), ('red', 'blue'))
        )
        raw = []
        tokens = 0
        for clarify in (False, True):
            h, q, ids = prompts(tokenizer, HEADERS[:2] + titles, commands, clarify)
            x = Interface.create(model, tokenizer, h, ids)
            values = (x.segment.ref @ x.axis).reshape(-1, 2)
            raw.append(0.5 * (values[:, 0] - values[:, 1]))
            tokens += int(x.segment.mask.sum())
            del x
        raw = torch.stack(raw, 1)
        if not ((raw[0] > 0) & (raw[1] < 0)).all():
            raise ValueError('Calibration failed')
        self.header = (raw[2:] / torch.where(raw[2:] >= 0, raw[0], -raw[1])).clamp(-1, 1)
        self.q = Interface.create(model, tokenizer, q, ids)
        self.direct = self.q.endpoints
        idx = torch.arange(len(self.direct), device=self.direct.device)
        t = torch.ones_like(self.direct)
        self.fixed = self.q.response(idx, 0.90 * t) / 0.90
        err = float((self.q.response(idx, t) - self.direct).abs().max())
        if err > 0.002:
            raise ValueError('Endpoint check failed')
        kv = sum(x.numel() * x.element_size() for a in self.q.segment.prefix.values() for x in a)
        self.meta = dict(
            plan=digest(plan.read_bytes()),
            raw=raw.tolist(),
            titles=titles,
            commands=commands,
            direct=self.direct.tolist(),
            fixed=self.fixed.tolist(),
            err=err,
            tokens=tokens + int(self.q.segment.mask.sum()),
            kv=kv,
            seconds=perf_counter() - start,
        )
        self.count = [0, 0]

    def response(self, q: torch.Tensor, t: torch.Tensor, kind: str) -> torch.Tensor:
        if kind == 'direct':
            return self.direct[q] * t
        if kind == 'fixed':
            return self.fixed[q] * t
        if kind != 'live':
            raise ValueError('Unrecognized read')
        self.count[int(torch.is_grad_enabled() and t.requires_grad)] += len(t)
        return self.q.response(q, t)

    def check(self) -> dict:
        """Finite difference on actual intervened last tokens, including both prefix banks."""
        row = torch.arange(8, device=self.direct.device)
        level = torch.linspace(-0.77, 0.83, 8, device=row.device, requires_grad=True)
        y = self.response(row, level, 'live')
        (grad,) = torch.autograd.grad(y.sum(), level)
        with torch.no_grad():
            eps = 0.001
            ref = (self.response(row, level + eps, 'live') - self.response(row, level - eps, 'live')) / (
                2 * eps
            )
            return dict(
                exact=grad.tolist(), finite=ref.tolist(), rel=float((ref - grad).norm() / grad.norm())
            )


def load() -> tuple:
    t = perf_counter()
    model, tokenizer = load_frozen(DEFAULT_MODEL, 'cuda')
    tokenizer.padding_side = 'left'
    meta = dict(
        init=perf_counter() - t,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        weights=sum(p.numel() for p in model.parameters()),
    )
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('Unexpected trainable backbone')
    teach = Text(model, tokenizer, STRESS)
    exam = Text(model, tokenizer, PLAN)
    if set(teach.meta['titles'] + teach.meta['commands']) & set(
        exam.meta['titles'] + exam.meta['commands']
    ):
        raise ValueError('Wording leak')
    meta.update(teach=teach.meta, exam=exam.meta, gradient=teach.check())
    return teach, exam, meta


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.80)
    a, b, z = load()
    print(z['gradient'], torch.cuda.max_memory_allocated())
