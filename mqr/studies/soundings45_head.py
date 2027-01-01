"""Local cross-time residuals on the three public ownership estimates."""
from __future__ import annotations

import torch
from torch import nn


def local_features(maps: torch.Tensor, operators: torch.Tensor) -> torch.Tensor:
    """Project [N,3,100] maps onto [300,100] local means, returning [N,100,9]."""
    if maps.ndim != 3 or maps.shape[1:] != (3,100) or operators.shape != (300,100):
        raise ValueError('expected three 10 by 10 maps and three spatial operators')
    return (maps @ operators.T).reshape(len(maps),9,100).transpose(1,2)


class Readout(nn.Module):
    """Correct two time differences with an odd pointwise map of nine local means."""

    def __init__(self, nonlinear: bool) -> None:
        super().__init__()
        activate = nn.SiLU if nonlinear else nn.Identity
        self.layers = nn.Sequential(
            nn.Linear(9,48), activate(), nn.Linear(48,48), activate(), nn.Linear(48,2))

    def residual(self, local: torch.Tensor) -> torch.Tensor:
        """[N,100,9] -> [N,2,100]. Negating all nine inputs reverses both outputs."""
        if local.ndim != 3 or local.shape[1:] != (100,9):
            raise ValueError('expected one nine-component vector at each intersection')
        signed = self.layers(torch.cat((local,-local), dim=0))
        return .5*(signed[:len(local)]-signed[len(local):]).transpose(1,2)

    def forward(self, maps: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        """[N,3,100] with unchanged current ownership and two corrected pseudo-past maps."""
        if maps.shape != (len(local),3,100):
            raise ValueError('mismatched three-frame batch')
        return torch.cat((maps[:,:1], maps[:,1:]-self.residual(local)), dim=1)
