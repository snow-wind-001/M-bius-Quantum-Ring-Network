"""E18: orthogonally constrained low-rank editing of the last native MLP."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F

from mqr.minicpm import LoRALinear


def _subspace(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Share a single numerical rank decision between the solve and its archive."""
    left, singular, vh = torch.linalg.svd(x, full_matrices=False)
    keep = singular > (singular[0]*1.e-10).clamp_min(1.e-9)
    return left, singular, vh, keep


def _max_norm(rows: torch.Tensor) -> float:
    return float(rows.norm(dim=1).max()) if rows.numel() else 0.


def _bounds(x: torch.Tensor, basis: torch.Tensor) -> tuple[float, float]:
    """For each row x = c @ basis + e, bound the two vector norms separately."""
    c = x @ basis.T
    bounds = _max_norm(c), _max_norm(x-c@basis)
    if not all(isfinite(value) for value in bounds):
        raise ValueError('Non-finite protection bound')
    return bounds


@dataclass
class Retained:
    """Right factor [rank,input], old row basis, and bounds on raw coefficient drift."""
    right: torch.Tensor
    basis: torch.Tensor
    coefficient_bound: float = 1.
    remainder_bound: float = 0.
    drift_bound: float = 0.

    @classmethod
    def begin(cls, anchors: torch.Tensor, rank: int) -> Retained:
        if anchors.ndim!=2 or not anchors.size(1) or not torch.isfinite(anchors).all() or rank<=0:
            raise ValueError('Malformed protection features')
        x = anchors.double()
        basis = row_basis(x)
        return cls(x.new_zeros(rank,x.size(1)),basis,*_bounds(x,basis))

    def proposal(self, inputs: torch.Tensor, coefficients: torch.Tensor, *,
                 protect: bool = True) -> Retained:
        """Fit incremental [N,R] coefficients in the orthogonal complement of old inputs."""
        x = inputs.double()
        y = coefficients.double()
        if (x.ndim!=2 or y.shape!=(len(x),self.right.size(0)) or x.size(1)!=self.right.size(1)
                or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
            raise ValueError('Incompatible low-rank request')
        if not len(x):
            return self
        u = x.clone()
        if protect:
            for _ in range(2):
                u = u-(u@self.basis.T)@self.basis
        # The solver never mutates the accepted matrix. A rank-deficient conflict
        # is rejected even if a least-squares fit would move an older answer.
        left, singular, vh, keep = _subspace(u)
        reciprocal = torch.where(keep, singular.reciprocal(), 0.)
        w = ((vh.T*reciprocal) @ left.T) @ y
        right = self.right+w.T
        delta = right-self.right
        error = float((x@delta.T-y).abs().max())
        if not torch.isfinite(right).all() or not isfinite(error) or error>1.e-6:
            raise ValueError('Infeasible protected update')
        # Past row decompositions stay valid by zero-padding their coefficients
        # when new basis rows are appended. Accumulate the worst column leakage,
        # including amplification of numerically discarded input directions.
        leak = delta @ self.basis.T
        bound = self.drift_bound + self.coefficient_bound*_max_norm(leak)
        bound += self.remainder_bound*_max_norm(delta)
        if protect and (not isfinite(bound) or bound>1.e-6 or
                        (leak.numel() and float(leak.abs().max())>1.e-7)):
            raise ValueError('Excessive protected coefficient drift')
        if not protect:
            return Retained(right,self.basis,self.coefficient_bound,self.remainder_bound,bound)
        basis = torch.cat([self.basis,vh[keep]],0)
        c, e = _bounds(x,basis)
        return Retained(right,basis,max(c,self.coefficient_bound),max(e,self.remainder_bound),bound)


def row_basis(x: torch.Tensor) -> torch.Tensor:
    """Return the right singular rows retained by the coefficient solver."""
    if not x.numel():
        return x
    _,_,vh,keep = _subspace(x)
    return vh[keep]


def residual(x: torch.Tensor, z: torch.Tensor, right: torch.Tensor, left: torch.Tensor) -> torch.Tensor:
    """Native last-token computation before RMSNorm. No masking of vocabulary competitors."""
    return z+F.linear(F.linear(x,right.to(x)),left.to(x))


def install(mlp: nn.Module, right: torch.Tensor, left: torch.Tensor) -> nn.Module:
    """Install an actual low-rank adapter and return the original layer to allow rollback."""
    base = mlp.down_proj
    r = len(right)
    if (not isinstance(base,nn.Linear) or r<1 or right.shape!=(r,base.in_features)
            or left.shape!=(base.out_features,r) or not torch.isfinite(right).all()
            or not torch.isfinite(left).all()):
        raise ValueError('Unexpected down projection or malformed factors')
    adapter = LoRALinear(base,rank=r,alpha=float(r)).to(base.weight.device).eval().requires_grad_(False)
    with torch.no_grad():
        adapter.lora_A.copy_(right)
        adapter.lora_B.copy_(left)
    mlp.down_proj = adapter
    return base

