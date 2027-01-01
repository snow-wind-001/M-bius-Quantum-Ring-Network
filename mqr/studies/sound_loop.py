"""A prequential mixture of a direct reader and a live Transformer writeback."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from mqr.studies.jetty_loop import Student, loss


def contrast(rows: torch.Tensor) -> torch.Tensor:
    """Normalize hidden-state differences for an adjacent text swap, [2T,D]."""
    if rows.ndim!=2 or rows.size(0)%2:
        raise ValueError('One counterfactual per query required')
    other = torch.arange(len(rows),device=rows.device)^1
    delta = rows-rows[other]
    if not torch.isfinite(delta).all() or torch.any(delta.norm(dim=1)<1.e-8):
        raise ValueError('Missing contrast')
    return F.normalize(delta)


def mixture(d: torch.Tensor, live: torch.Tensor, odds: torch.Tensor) -> torch.Tensor:
    """Exact log odds for a probability mixture, stable even near 0 and 1."""
    def evidence(k):
        return torch.logaddexp(F.logsigmoid(k*d),odds+F.logsigmoid(k*live))
    return evidence(1)-evidence(-1)


class Gated(Student):
    """Use only *past* feedback as branch weights. Native Qwen layers remain frozen."""
    def __init__(self, seeds: list[int], width: int, adaptive: bool):
        super().__init__(seeds,width)
        self.adaptive = adaptive
        self.register_buffer('odds',torch.zeros(len(seeds),dtype=torch.float64))
        self.pending = None

    def forward(self, text, idx, mail, sender, q, mode: str) -> tuple:
        if self.training and torch.is_grad_enabled() and self.pending is not None:
            raise ValueError('A previous decision is pending')
        live,h,path = super().forward(text,idx,mail,sender,q,'live' if mode=='force' else mode)
        if mode in ('direct','cut','force') or not self.adaptive:
            return live,h,path
        direct = h*(self.w[idx,1]*text.query[q]).sum(1)
        score = mixture(direct,live,self.odds[idx].to(live))
        if self.training and torch.is_grad_enabled():
            if not torch.equal(idx,torch.arange(len(self.odds),device=idx.device)):
                raise ValueError('One purchase at a time per student')
            self.pending = tuple(v.detach().double() for v in (direct,live,score))
        return score,h,path

    @torch.no_grad()
    def settle(self, bit: torch.Tensor) -> torch.Tensor:
        """Per-student direct, writeback, and mixture losses fixed before this receipt."""
        if self.pending is None or bit.shape!=self.odds.shape or not ((bit==0)|(bit.abs()==1)).all():
            raise ValueError('Missing decision or invalid feedback')
        losses = torch.stack([loss(s,bit) for s in self.pending],1)
        if not torch.isfinite(losses).all():
            raise ArithmeticError('Invalid log loss')
        self.odds.add_(losses[:,0]-losses[:,1])
        self.pending = None
        return losses
