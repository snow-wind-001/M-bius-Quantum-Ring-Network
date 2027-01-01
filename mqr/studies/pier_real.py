"""E35. Live semantic read/write through four frozen Qwen blocks with native token evidence."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from mqr.studies.relay_feedback import FinalKeys

START, STOP = 24, 28


def canonical(scores: torch.Tensor) -> torch.Tensor:
    """Debias the binary token margin by swapping order, [...,2] to [...]."""
    return .5*(scores[..., 0] - scores[..., 1])


def turn(h: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """J = [[0,-1],[1,0]] then additive write. The first two writes have no aliasing."""
    return torch.stack([score-h[..., 1], h[..., 0]], -1)


@dataclass
class Tail:
    """Frozen last-token states and per-question prefixes. Raw scores are A minus B."""
    base: torch.nn.Module
    x: torch.Tensor
    mask: torch.Tensor
    pos: torch.Tensor
    prefix: dict
    axis: torch.Tensor

    def forward(self, ids: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
        """Recompute nonlinear final four blocks with additive input [B,1024]."""
        z = (self.x[ids]+dx)[:, None]
        position = self.pos[ids]
        rope = self.base.rotary_emb(z, position)
        cache = FinalKeys(self.prefix, ids)
        mask = self.mask[ids]
        for layer in range(START, STOP):
            z = self.base.layers[layer](z, attention_mask=mask, position_ids=position,
                                        past_key_values=cache, position_embeddings=rope)
        return self.base.norm(z)[:, 0] @ self.axis


@dataclass
class Questions:
    """A gradient direction for each clean prompt, with labels and split membership absent."""
    tail: Tail
    direction: torch.Tensor
    rate: torch.Tensor
    cap: torch.Tensor
    index: torch.Tensor
    score: torch.Tensor

    def ask(self, ids: torch.Tensor, j: int, request: torch.Tensor) -> torch.Tensor:
        """Bound the activation perturbation. Keep the frozen transform differentiable."""
        loc = self.index[ids, j].flatten()
        goal = torch.stack([request, -request], -1).flatten()
        cap = self.cap[loc]
        radius = cap * torch.tanh(goal/(cap*self.rate[loc]).clamp_min(1.e-10))
        pulse = radius[:, None]*self.direction[loc]
        return canonical(self.tail.forward(loc, pulse).view(*ids.shape, 2))


def evidence(v: torch.Tensor) -> torch.Tensor:
    """A bounded semantic event, same scale for each domain."""
    return 2. * torch.tanh(v/2.)


def start(n: int, like: torch.Tensor, mode: str) -> torch.Tensor:
    """Per-student independent initialization [N,4]."""
    coeff = [1/3, 1/3, 1/3, 0.] if mode == 'linear' else [.5, .5, .5, 0.]
    return like.new_tensor(coeff).repeat(n, 1)


def margin(q: Questions, ids: torch.Tensor, theta: torch.Tensor, mode: str,
           trace: list | None = None) -> torch.Tensor:
    """Inputs [students,examples], positive means first semantic option in canonical order."""
    scores = q.score[ids]
    a, u, both = scores.unbind(-1)
    if mode in ('agent', 'user', 'pair', 'mean'):
        return dict(agent=a, user=u, pair=both, mean=scores.mean(-1))[mode]
    r, k, w, b = theta[:, None, :].unbind(-1)
    if mode == 'linear':
        return r*a + k*u + w*both + b
    if mode not in ('live', 'cut'):
        raise ValueError(mode)
    h = turn(torch.zeros_like(scores[..., :2]), evidence(a))
    change = r*h[..., 0]
    adapted = q.ask(ids, 1, change)
    if trace is not None:
        trace.append(change)
    h = turn(h, evidence(adapted if mode == 'live' else u))
    request = k*h[..., 1] + w*h[..., 0] + b
    if trace is not None:
        trace.append(request)
    return q.ask(ids, 2, request)


def fit(q: Questions, ids: torch.Tensor, labels: torch.Tensor,
        initial: torch.Tensor, mode: str) -> tuple:
    """Four independent steps over paid examples only. Adam state resets between lessons."""
    if ids.shape != labels.shape or ids.numel() == 0 or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Expected paid binary labels")
    theta = torch.nn.Parameter(initial.detach().clone())
    opt = torch.optim.Adam([theta], lr=.1)
    gradients = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        s = margin(q, ids, theta, mode)
        F.softplus((2*labels-1)*s).mean(-1).sum().backward()
        gradients.append(theta.grad.detach().clone())
        opt.step()
    audit = dict(update=(theta.detach()-initial).norm(dim=-1).tolist(),
                 grad=torch.stack(gradients, 1).norm(dim=-1).tolist(),
                 feedback_grad=torch.stack(gradients, 1)[..., 0].abs().tolist())
    return theta.detach(), audit
