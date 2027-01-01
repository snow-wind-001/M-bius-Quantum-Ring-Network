"""A natural instruction precedes a stream. Only one bit may reach the answer prompt."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mqr.studies.factor_loop import CAP, quantize
from mqr.studies.relay_feedback import WIDTH, STOP, Segment, advance, basis

ARMS = ('live', 'blind', 'local')
CUTS = ('cut', 'first', 'swap')
PROBE = '10x10 Go. Is the condition you were asked to remember true? Answer A for yes or B for no. Answer:'
TEMPLATES = (
    ('In the {} block, check whether the first black stone is in the {} half.',
     ('first', 'second', 'third'), ('upper', 'right')),
    ('Remember if Black started the {} group of four moves on the {} side of the board.',
     ('initial', 'middle', 'last'), ('upper', 'right')),
    ('For the {} four plays, did the opening black move land in the {}?',
     ('first', 'second', 'third'), ('top five rows', 'five rightmost columns')),
    ('Focus on the {} group. Did Black play first in the {} half there?',
     ('first', 'middle', 'last'), ('top', 'right')),
    ('Inspect moves {}. Was the earliest black stone there placed in {}?',
     ('one to four', 'five to eight', 'nine to twelve'), ('rows 6 through 10', 'columns F through K')),
)
PROMPTS = [template.format(a, b) for template, positions, axes in TEMPLATES
           for a in positions for b in axes]


class Words:
    """Mean centre on teaching instructions only. No task or atom labels in the map."""

    def __init__(self, engine, tokenizer):
        self.engine = engine
        words = Segment.build(engine.model.model, tokenizer, PROMPTS, STOP).ref
        self.keys = F.normalize(words-words[:18].mean(0))
        m, p, g = basis(engine.zero[:100], WIDTH, .45)
        self.events = F.normalize(((engine.zero[:100]-m) @ p)*g)
        self.p, self.g = p, g
        self.neutral = F.normalize(engine.write(engine.zero[[34]]))


class SwitchWriter(nn.Module):
    """Train by straight-through credit. Deployment evaluates one event per history."""

    def __init__(self, size: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.when = nn.Parameter(.01*torch.randn(size, 3, generator=g))
        self.how = nn.Parameter(.04*torch.randn(size, WIDTH, generator=g))
        self.feedback = nn.Parameter(.08*torch.randn(WIDTH, WIDTH, generator=g))
        self.cross = nn.Parameter(.03*torch.randn(WIDTH, WIDTH, generator=g))
        self.direct = nn.Parameter(.03*torch.randn(WIDTH, generator=g))
        self.read = nn.Parameter(torch.tensor([2., 0.]))

    def forward(self, words: Words, cues: torch.Tensor, moves: torch.Tensor, mode: str) -> tuple:
        """Inputs [B,D] frozen text and [B,T] public point indices, no target metadata."""
        if mode not in ARMS+CUTS or moves.shape[1] < 12 or len(moves) != len(cues):
            raise ValueError('Expected a full three-block episode and one instruction per row')
        engine = words.engine
        soft = (cues @ self.when).softmax(1)
        slot = soft.argmax(1)
        if mode == 'first':
            slot = torch.zeros_like(slot)
        c = F.normalize(cues @ self.how)
        h = advance(c.new_zeros(len(c), 2*WIDTH), c)
        # All three possible writes are four clock steps apart, so J^4=I.
        ctx = h[:, :WIDTH] if mode != 'blind' else words.neutral.expand_as(c)
        d = F.normalize(ctx @ self.feedback) @ engine.inject.T
        if self.training:
            ids = moves[:, (0, 4, 8)].reshape(-1)
            d = d[:, None].expand(-1, 3, -1).reshape(len(ids), -1)
        else:
            ids = moves.gather(1, (4*slot)[:, None])[:, 0]
        pulse = CAP*engine.event.x[ids].norm(dim=1, keepdim=True)*d
        if pulse.requires_grad:
            pulse.retain_grad()
        if mode == 'local':
            delta = pulse
        elif mode == 'cut':
            delta = torch.zeros_like(pulse)
        else:
            delta = engine.event.forward(engine.model.model, ids, pulse)-engine.zero[ids]
        response = F.normalize((delta @ words.p)*words.g)
        a = words.events[ids]
        z = quantize(a @ self.direct + ((a @ self.cross)*response).sum(1))
        if self.training:
            hard = F.one_hot(slot, 3).to(soft)
            mask = hard+(soft-soft.detach())
            z = (z.reshape(-1, 3)*mask).sum(1)
        # Erase instruction after write. Read at the common final phase, no side channel.
        h = advance(h, F.pad(z[:, None], (0, WIDTH-1)))
        h = torch.cat((h[:, :WIDTH], torch.zeros_like(c)), dim=1)
        for _ in range((moves.shape[1]-1) % 4):
            h = advance(h, torch.zeros_like(c))
        for _ in range((1-moves.shape[1]) % 4):
            h = advance(h, torch.zeros_like(c))
        return self.read[0]*h[:, 0]+self.read[1], slot, z, pulse
