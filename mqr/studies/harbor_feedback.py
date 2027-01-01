"""E34b. Differentiable cross-layer writes and matched history-preserving cuts."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from mqr.studies.relay_feedback import Segment


def shift(h: torch.Tensor, write: torch.Tensor) -> torch.Tensor:
    """Orthogonal slot permutation followed by overwrite, newest in slot 0."""
    return torch.cat((write.unsqueeze(-2), h.roll(1, dims=-2)[..., 1:, :]), dim=-2)


@dataclass
class Dialogues:
    """Clean per-turn features. No corpus statistics, labels or cross-utterance KV."""
    base: torch.nn.Module
    part: Segment
    clean: torch.Tensor
    offset: torch.Tensor
    rows: torch.Tensor

    def features(self, ids: torch.Tensor, theta: torch.Tensor, mode: str,
                 trace: list | None = None, pulse: float = .05) -> torch.Tensor:
        """Indices [students,examples], maps [students,D+3] to normalized features [S,N,D]."""
        if mode not in ('live', 'cut', 'mute'):
            raise ValueError(mode)
        s, n = ids.shape
        d = self.clean.shape[-1]
        if theta.shape != (s, d + 3):
            raise ValueError('Unexpected parameter sizes')
        gain = 1 + .5 * theta[:, None, :d].tanh()
        lag = theta[:, d:]
        h = self.clean.new_zeros(s, n, 3, d)
        for t, loc in enumerate(self.rows[ids].unbind(-1)):
            idx = loc.flatten()
            u = self.clean[idx]
            if t and mode != 'mute':
                weights = lag[:, :t].softmax(-1)
                mem = (h[:, :, :t] * weights[:, None, :, None]).sum(2)
                delta = F.normalize(gain * mem, dim=-1).reshape(s*n, d)
                delta = delta * (pulse * self.part.x[idx].norm(dim=-1, keepdim=True))
                if trace is not None:
                    trace.append(delta)
                # Also execute these blocks in cut mode to match the forward budget.
                intervened = self.part.forward(self.base, idx, delta)
                if mode == 'live' or t == 3:
                    u = intervened
            z = F.normalize(u - self.offset[idx], dim=-1).view(s, n, d)
            if t < 3:
                h = shift(h, z)
        return z


def means(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Balanced class centres from paid support only. Missing class => tied margin."""
    mask = F.one_hot(y.long(), 2).to(z).transpose(1, 2)
    counts = mask.sum(-1, keepdim=True)
    return (mask @ z) / counts.clamp_min(1.) * (counts.amin(1, keepdim=True) > 0)


def decide(z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Nearest-centre predictions [student,example], ties assigned to zero."""
    score = (z - c.mean(1, keepdim=True)) * (c[:, 1] - c[:, 0])[:, None]
    return (score.sum(-1) > 0).long()


def fit(engine: Dialogues, ids: torch.Tensor, y: torch.Tensor,
        start: torch.Tensor, mode: str) -> tuple[torch.Tensor, dict]:
    """Separate Adam moments per student and course, three passes over paid labels."""
    theta = torch.nn.Parameter(start.detach().clone())
    adam = torch.optim.Adam([theta], lr=.1)
    grads = []
    for _ in range(3):
        adam.zero_grad(set_to_none=True)
        c = means(engine.features(ids, theta, mode), y)
        loss = -(c[:, 0] - c[:, 1]).square().sum()
        loss.backward()
        grads.append(theta.grad.detach().norm(dim=1))
        adam.step()
    audit = dict(grad_norm=torch.stack(grads, 1).tolist(),
                 step_norm=(theta.detach() - start).norm(dim=-1).tolist())
    return theta.detach(), audit


@torch.no_grad()
def predict(engine: Dialogues, ids: torch.Tensor, y: torch.Tensor, quiz: torch.Tensor,
            theta: torch.Tensor, mode: str, saved: torch.Tensor | None = None) -> tuple:
    """Query labels never enter the readout."""
    c = means(engine.features(ids, theta, mode), y) if saved is None else saved
    z = engine.features(quiz, theta, mode)
    return decide(z, c), c, z
