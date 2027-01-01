"""E17. Transport optimizer increments using paid directions, then test response retirement."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn

from mqr.studies.jetty_loop import Online, read_mail


def flatten(student: nn.Module) -> torch.Tensor:
    """One row per student, containing all writable coefficients."""
    return torch.cat([p.detach().reshape(len(p), -1) for p in student.parameters()], 1)


def orthogonalize(x: torch.Tensor, basis: list[torch.Tensor]) -> torch.Tensor:
    """Two passes of modified Gram-Schmidt, suppressing numerically null rows."""
    n = x.norm(dim=1, keepdim=True)
    for _ in range(2):
        for u in basis:
            x = x - (x*u).sum(1, keepdim=True)*u
    size = x.norm(dim=1, keepdim=True)
    return torch.where(size > 1.e-6*n, x/size.clamp_min(1.e-12), torch.zeros_like(x))


def steer(step: torch.Tensor, basis: list[torch.Tensor]) -> torch.Tensor:
    """Rescale parallel components of [N,P] and preserve each row norm."""
    if not basis:
        return step
    target = step
    for u in basis:
        dot = (step*u).sum(1, keepdim=True)
        target = target + torch.where(dot > 0., 2.*dot, -.9*dot)*u
    return target*(step.norm(dim=1, keepdim=True)/target.norm(dim=1, keepdim=True).clamp_min(1.e-12))


class Transfer(Online):
    """Independent row-wise Adam, plus a bank of realized earlier skill increments."""
    def __init__(self, model: nn.Module, mode: str):
        super().__init__(model)
        if mode not in ('skill', 'random', 'plain'):
            raise ValueError('Unknown metric')
        self.mode = mode
        self.basis = []
        self.start = flatten(model)
        self.effects = []

    @torch.no_grad()
    def seal(self) -> None:
        now = flatten(self.model)
        delta = now - self.start
        if self.mode == 'random':
            gen = torch.Generator().manual_seed(17031 + len(self.basis))
            delta = torch.randn(delta.shape, generator=gen).to(delta.device)*(delta.norm(dim=1, keepdim=True)>0)
        if self.mode != 'plain':
            self.basis.append(orthogonalize(delta, self.basis))
        self.start = now

    @torch.no_grad()
    def update(self, evidence: torch.Tensor) -> torch.Tensor:
        before = flatten(self.model)
        super().update(evidence)
        delta = flatten(self.model) - before
        result = steer(delta, self.basis)
        if self.basis:
            parts = (before + result).split([p[0].numel() for p in self.model.parameters()], 1)
            for p, v in zip(self.model.parameters(), parts):
                p.copy_(v.view_as(p))
        actual = flatten(self.model) - before
        self.effects.append(torch.stack([delta.norm(dim=1), (actual-delta).norm(dim=1)], 1).cpu().tolist())
        return actual.norm(dim=1)


def distill(x: torch.Tensor, residual: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Ridge fit on [N,T,P] in the T-dimensional dual. Only rows with paid support enter."""
    a = x.double()*valid[:, :, None]
    y = residual.double()*valid
    gram = a @ a.transpose(1, 2)
    gram.diagonal(dim1=1, dim2=2).add_(.01)
    w = torch.linalg.solve(gram, y.unsqueeze(-1))
    return (a.transpose(1, 2) @ w).squeeze(2).to(x.dtype)


def approve(old: torch.Tensor, new: torch.Tensor, eligible: torch.Tensor,
            hold: torch.Tensor) -> torch.Tensor:
    """Old and closed scores [N,T]. Require both partitions plus all supported decisions."""
    finite = (torch.isfinite(old) & torch.isfinite(new)).all(1)
    stable = (((old > 0) == (new > 0)) | ~eligible).all(1)
    return finite & stable & (eligible & hold).any(1) & (eligible & ~hold).any(1)


@dataclass(frozen=True)
class Compact:
    """Executable path without injection, writeback, optimizer, or teacher object."""
    gate: torch.Tensor
    read: torch.Tensor

    def predict(self, heading: torch.Tensor, value: torch.Tensor, query: torch.Tensor,
                idx: torch.Tensor, mail: torch.Tensor, sender: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        beta = torch.exp((self.gate @ heading.T).clamp(-6., 6.))[idx]
        h = read_mail(mail, sender, beta, value)
        return h*(self.read[idx]*query[q]).sum(1)

    def release(self, ok: torch.Tensor) -> Compact:
        """Materialize only certified rows. A clone prevents retaining the full tensor storage."""
        if ok.dtype != torch.bool or ok.shape != (len(self.read),):
            raise ValueError('Invalid admission mask')
        return Compact(self.gate[ok].clone(), self.read[ok].clone())

