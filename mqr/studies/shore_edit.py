"""Scope-conditioned embedding to final-token residual. No alias list during inference."""
from __future__ import annotations

from contextlib import contextmanager
from math import sqrt
from typing import Iterator

import torch
from torch import nn
from torch.nn import functional as F

from mqr.studies.sound_lora import Retained


def key(embeddings: torch.Tensor) -> torch.Tensor:
    """Make a unit-length [2*H] row from one or two [K,H] token vectors."""
    if embeddings.ndim != 2 or not 1 <= len(embeddings) <= 2:
        raise ValueError('Expected a one- or two-token alias')
    x = F.normalize(embeddings, dim=1)
    return F.pad(x, (0, 0, 2-len(x), 0)).reshape(-1)/sqrt(len(x))


def write(previous: Retained, rows: torch.Tensor, targets: torch.Tensor) -> Retained:
    """Fit absolute one-hot responses, with earlier writes protected."""
    if rows.ndim != 2 or targets.shape != (len(rows),) or targets.dtype != torch.long:
        raise ValueError('Bad calibration batch')
    if (targets < 0).any() or (targets >= len(previous.right)).any():
        raise ValueError('Unknown address')
    expected = F.one_hot(targets, num_classes=len(previous.right)).double()
    increment = expected - rows.double() @ previous.right.T
    return previous.proposal(rows, increment)


def amplitude(vocabulary: torch.Tensor, left: torch.Tensor, ids: torch.Tensor) -> float:
    """Bound the shared gain from [V,H] pre-RMS vocabulary rows and [H,R] directions."""
    if (vocabulary.ndim != 2 or left.ndim != 2 or left.size(0) != vocabulary.size(1)
            or ids.shape != (left.size(1),) or vocabulary.size(0) < 2):
        raise ValueError('Invalid token directions')
    response = vocabulary @ left
    col = torch.arange(len(ids), device=ids.device)
    target = response[ids, col]
    response[ids, col] = -torch.inf
    margin = (target - response.amax(0)).min()
    if not torch.isfinite(margin) or margin <= 0:
        raise ValueError('No strict winning direction')
    return float(4*vocabulary.norm(dim=1).max()/margin)


class WindowEdit(nn.Module):
    """Frozen rank-R cross-layer update. The only personal tensor is [R,2H]."""

    def __init__(self, right: torch.Tensor, left: torch.Tensor, gain: float):
        super().__init__()
        if (right.ndim != 2 or left.ndim != 2 or right.shape != (left.size(1), 2*left.size(0))
                or not 0 < gain < float('inf') or not torch.isfinite(right).all()
                or not torch.isfinite(left).all()):
            raise ValueError('Malformed factors')
        self.register_buffer('right', right.detach().contiguous())
        self.register_buffer('left', left.detach().contiguous())
        self.gain = float(gain)

    def read(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Search all contiguous length-1/2 windows. Return response [B,R] and max [B]."""
        if x.ndim != 3 or x.shape[:2] != mask.shape or x.size(1) == 0 or mask.dtype != torch.bool:
            raise ValueError('Expected [B,T,H] and Boolean token mask')
        before, last = self.right.chunk(2, dim=1)
        u = F.normalize(x, dim=-1)
        single = F.linear(u, last)
        doubles = (F.linear(u[:, :-1], before) + single[:, 1:])/sqrt(2.)
        out = torch.cat([single, doubles], dim=1)
        valid = torch.cat([mask, mask[:, :-1] & mask[:, 1:]], dim=1)
        out = out.masked_fill(~valid[:, :, None], 0.)
        peak, pos = out.amax(-1).max(1)
        selected = out[torch.arange(len(x), device=x.device), pos]
        return torch.where(peak[:, None] >= .95, selected, 0.), peak

    def forward(self, z: torch.Tensor, response: torch.Tensor, enabled: torch.Tensor) -> torch.Tensor:
        """Add a low-rank response at [B,H], gated by an explicit per-request scope."""
        if (z.ndim != 2 or enabled.dtype != torch.bool or enabled.shape != (len(z),)
                or response.shape != (len(z), len(self.right))):
            raise ValueError('Incompatible token or scope')
        shift = F.linear(response, self.left) * (self.gain*z.norm(dim=1, keepdim=True))
        return torch.where(enabled[:, None], z + shift, z)

    @contextmanager
    def attached(self, decoder: nn.Module, mask: torch.Tensor, enabled: torch.Tensor) -> Iterator[None]:
        """Attach to one frozen decoder call. Edits only its final context position."""
        pending = []

        def read(module, args, output):
            if pending:
                raise ValueError('Repeated embedding before readout')
            pending.append(self.read(output, mask)[0])

        def add(module, args):
            if not pending:
                raise ValueError('No input embedding')
            x = args[0]
            updated = x.clone()
            updated[:, -1] = self(x[:, -1], pending.pop(), enabled)
            return (updated, *args[1:])

        first = decoder.embed_tokens.register_forward_hook(read)
        try:
            last = decoder.norm.register_forward_pre_hook(add)
            try:
                yield
            finally:
                last.remove()
        finally:
            first.remove()
