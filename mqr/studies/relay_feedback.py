"""Differentiable final-token Qwen3 blocks and a shared orthogonal event memory."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

START, STOP, LAST = 10, 18, 28
WIDTH = 20
EVENT_CAP, QUESTION_CAP = .05, .15


class FinalKeys:
    """Immutable prefix. Append the differentiable current key/value for one call only."""

    def __init__(self, prefix: dict, index: torch.Tensor):
        self.prefix, self.index = prefix, index

    def update(self, k: torch.Tensor, v: torch.Tensor, layer: int, kwargs: dict) -> tuple:
        old = self.prefix[layer]
        return tuple(torch.cat((p.index_select(0, self.index), now), dim=-2)
                     for p, now in zip(old, (k, v)))


@dataclass
class Segment:
    """Each [B,D] input stores the last live token. Left padding ends before it."""
    x: torch.Tensor
    mask: torch.Tensor
    positions: torch.Tensor
    prefix: dict
    ref: torch.Tensor
    stop: int

    @classmethod
    @torch.no_grad()
    def build(cls, base: nn.Module, tokenizer, texts: list[str], stop: int) -> Segment:
        encoded = tokenizer(texts, padding=True, return_tensors='pt').to(base.device)
        mask = encoded.attention_mask
        if not mask[:, -1].all():
            raise ValueError("Left padding is required")
        pos = (mask.cumsum(1)-1).masked_fill(mask == 0, 0)
        out = base(input_ids=encoded.input_ids, attention_mask=mask, position_ids=pos,
                   use_cache=True, output_hidden_states=True, return_dict=True)
        layers = out.hidden_states
        prefix = {j: tuple(z[:, :, :-1].contiguous() for z in out.past_key_values[j])
                  for j in range(START, stop)}
        return cls(layers[START][:, -1].contiguous(), mask[:, None, None, :].bool(),
                   pos[:, -1:], prefix, layers[stop][:, -1].contiguous(), stop)

    def forward(self, base: nn.Module, index: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
        """Recompute the perturbed last token only, through blocks [10, stop)."""
        x = (self.x[index] + dx)[:, None]
        pos = self.positions[index]
        rope = base.rotary_emb(x, pos)
        kv = FinalKeys(self.prefix, index)
        mask = self.mask[index]
        for j in range(START, self.stop):
            x = base.layers[j](x, attention_mask=mask, position_ids=pos,
                               past_key_values=kv, position_embeddings=rope)
        return (base.norm(x) if self.stop == LAST else x)[:, 0]


def basis(x: torch.Tensor, d: int, power: float) -> tuple:
    """Unlabelled first d PCA coordinates and partial whitening."""
    mean = x.mean(0)
    _, s, vt = torch.linalg.svd((x-mean).cpu().double(), full_matrices=False)
    u = vt[:d].T.to(x)
    return mean, u, (s[0]/s[:d]).pow(power).to(x)


class Engine:
    """Frozen computation, no optimizer state or persistent history."""

    def __init__(self, model, tokenizer, events: list[str], questions: list[str], ids: list[int]):
        tokenizer.padding_side = "left"
        self.model = model
        self.ab = ids
        self.event = Segment.build(model.model, tokenizer, events, STOP)
        self.question = Segment.build(model.model, tokenizer, questions, LAST)
        self.rows = model.lm_head.weight[ids].detach()
        self.device = self.rows.device
        self.diagnostics = {}
        for name, part in (("events", self.event), ("questions", self.question)):
            idx = torch.arange(len(part.x), device=self.device)
            actual = part.forward(model.model, idx, torch.zeros_like(part.x))
            error = float((actual-part.ref).abs().max())
            relative = float((actual-part.ref).norm()/part.ref.norm())
            self.diagnostics[name] = dict(max_abs=error, relative_l2=relative)
            if relative > 1e-4 or not torch.isfinite(actual).all():
                raise RuntimeError(f"Prefix cache mismatch {name}: {error}, {relative}")
            if name == "events":
                self.zero = actual
        self.mean, self.proj, self.gain = basis(self.zero, WIDTH, .35)
        _, self.inject, _ = basis(self.event.x, WIDTH, 0.)
        # Questions are encoded separately. No answer or history enters calibration.
        q = self.question
        m, vec, scale = basis(q.x, len(q.x)-1, .65)
        context = F.normalize(((q.x-m) @ vec)*scale)
        self.context = F.normalize(F.pad(context, (1, 0), value=.35))
        delta = torch.zeros_like(q.x, requires_grad=True)
        idx = torch.arange(len(q.x), device=self.device)
        ab = F.linear(q.forward(model.model, idx, delta), self.rows)
        grad, = torch.autograd.grad((ab[:, 0]-ab[:, 1]).sum(), delta)
        self.direction = F.normalize(grad)
        self.rate = grad.norm(dim=1)
        self.cap = QUESTION_CAP*q.x.norm(dim=1)
        self.diagnostics["query_margin_gradient_norm"] = self.rate.tolist()
        self.diagnostics["ab_error"] = float((ab.detach()-F.linear(q.ref, self.rows)).abs().max())
        if self.rate.min() <= 0:
            raise RuntimeError("No gradient into the questions")

    def write(self, u: torch.Tensor) -> torch.Tensor:
        return F.normalize(((u-self.mean) @ self.proj) * self.gain)

    def answer(self, score: torch.Tensor, q: int, full: bool = False) -> torch.Tensor:
        """A gradient-calibrated pulse, followed by the actual nonlinear layers."""
        idx = torch.full((len(score),), q, dtype=torch.long, device=self.device)
        strength = self.cap[q]*torch.tanh(3*score/(self.cap[q]*self.rate[q]))
        z = self.question.forward(self.model.model, idx, strength[:, None]*self.direction[q])
        return self.model.lm_head(z) if full else F.linear(z, self.rows)


def advance(h: torch.Tensor, write: torch.Tensor) -> torch.Tensor:
    """For h=[B,2d], apply J and add a d-dimensional observation."""
    u, v = h.chunk(2, dim=1)
    return torch.cat((write-v, u), dim=1)


class Relay(nn.Module):
    """Only these small parameters train. Readout never sees event IDs or raw logits."""

    def __init__(self, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.mapping = nn.Parameter(.02 * torch.randn(2*WIDTH, WIDTH, generator=g))
        self.gate = nn.Parameter(torch.zeros(2*WIDTH+1))
        self.readout = nn.Parameter(.01 * torch.randn(1+2*WIDTH+WIDTH**2, 12, generator=g))

    def events(self, engine: Engine, moves: torch.Tensor, mode: str) -> tuple:
        """Causal writes with no question information. Actions are chosen later."""
        if mode not in ("live", "cut", "cut2", "half", "mute", "raw_residual"):
            raise ValueError(mode)
        h = self.mapping.new_zeros((len(moves), 2*WIDTH))
        gates, pulses = [], []
        for t, ids in enumerate(moves.T):
            i = ids+100*(t % 2)
            u = engine.zero[i]
            if t > 0 and mode != "cut" and not (t == 1 and mode == "cut2"):
                r = F.normalize(h)
                g = torch.sigmoid(self.gate[0]+r @ self.gate[1:])
                if mode == "half":
                    g = torch.full_like(g, .5)
                if mode == "mute":
                    g = torch.zeros_like(g)
                w = r @ self.mapping
                dx = w / torch.sqrt(1+w.square().sum(1, keepdim=True))
                x = engine.event.x[i]
                pulse = (EVENT_CAP*x.norm(dim=1)*g)[:, None]*(dx @ engine.inject.T)
                gates.append(g)
                pulses.append(pulse)
                if pulse.requires_grad:
                    pulse.retain_grad()
                u = u+pulse if mode == "raw_residual" else engine.event.forward(
                    engine.model.model, i, pulse)
            h = advance(h, engine.write(u))
        return h, gates, pulses

    def score(self, h: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """A single shared, question-modulated bilinear dictionary."""
        a, b = F.normalize(h).chunk(2, dim=1)
        phi = torch.cat((torch.ones_like(a[:, :1]), a, b,
                         (a[:, :, None]*b[:, None, :]).flatten(1)), dim=1)
        return phi @ (self.readout @ context)
