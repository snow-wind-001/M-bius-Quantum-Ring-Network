"""E11 instruction-conditioned compression of four old decisions to one retained bit."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mqr.studies.factor_loop import CAP
from mqr.studies.relay_feedback import WIDTH, advance

ARMS = ('live', 'blind', 'local')
CUTS = ('cut', 'swap', 'mux')


class Channel(nn.Module):
    """Early instruction -> event pulse -> late residual -> one signed memory.

    The event token is the last (white) move in the selected four-move segment.
    The four predictions are computed by the student's existing, frozen skills.
    """

    def __init__(self, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.encoder = nn.Parameter(.12*torch.randn(4, WIDTH, generator=gen))
        self.decoder = nn.Parameter(.05*torch.randn(WIDTH, 4, generator=gen))
        self.direct = nn.Parameter(torch.zeros(4))

    def forward(self, engine, point: torch.Tensor, atoms: torch.Tensor,
                query: torch.Tensor, mode: str) -> tuple:
        """White indices [N] in 0..99, old signs [N,4], retrieved anonymous key [N]."""
        if (mode not in ARMS+CUTS or point.shape != query.shape or point.ndim != 1
                or atoms.shape != (len(point), 4) or not ((point >= 0) & (point < 100)).all()):
            raise ValueError('Incompatible writer request')
        if mode == 'mux':
            return atoms.gather(1, query[:, None]).squeeze(1), None
        if mode == 'blind':
            query = torch.zeros_like(query)
        if mode == 'swap':
            query = (query+1) % 4
        cue = F.one_hot(query, 4).to(atoms)
        # J^(4k+3) [cue,0] immediately before the last event equals [0,-cue].
        state = torch.cat([torch.zeros_like(cue), -cue], 1)
        context = -state[:, 4:]
        event = point+100
        direction = F.normalize(context @ self.encoder) @ engine.inject.T
        pulse = CAP*engine.event.x[event].norm(dim=1, keepdim=True)*direction
        if pulse.requires_grad:
            pulse.retain_grad()
        if mode == 'cut':
            change = torch.zeros_like(pulse)
        elif mode == 'local':
            change = pulse
        else:
            change = engine.event.forward(engine.model.model, event, pulse)-engine.zero[event]
        response = F.normalize((change @ engine.proj)*engine.gain)
        score = (atoms*(self.direct + response @ self.decoder)).sum(1)
        return score, pulse


def retain(score: torch.Tensor, remaining: int) -> torch.Tensor:
    """Erase old coordinates, write the bit in the current phase and propagate to the query."""
    if score.ndim != 1 or type(remaining) is not int or remaining < 0:
        raise ValueError('Need one decision per row and a nonnegative lag')
    bit = torch.where(score >= 0, 1., -1.)[:, None]
    blank = torch.zeros_like(bit)
    state = advance(torch.cat([blank, blank], dim=1), bit)
    for _ in range(remaining):
        state = advance(state, blank)
    return state[:, remaining % 2]*(-1 if remaining % 4 >= 2 else 1)
