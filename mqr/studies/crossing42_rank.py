"""E42. Rank training targets are derived solely from the three paid ownership maps."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from mqr.studies.arc_engine import L, R
from mqr.studies.strait41_space import Spatial, cost


class Comparison(Spatial):
    """[N,3,32,10,10] to current and two reconstructed snapshots at query time."""

    def __init__(self, joint: bool = False) -> None:
        super().__init__()
        self.joint = joint

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.joint:
            return super().forward(x)
        h = self.stem(x.reshape(-1, 32, 10, 10))
        for i, layer in enumerate(self.blocks):
            h = layer(h)
            if i == 2:
                views = h.reshape(len(x), 3, 48, 10, 10)
                difference = views[:, :1, 24:]-views[:, 1:, 24:]
                lag = torch.cat((views[:, 1:, :24], difference), 2)
                h = torch.cat((views[:, :1], lag), 1).reshape_as(h)
        u = torch.tanh(self.out(h)).reshape(len(x), 3, 100)
        return torch.cat((u[:, :1], u[:, :1]-2*u[:, 1:]), 1)


def field_gaps(y: torch.Tensor, pts: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
    """[B,3,100], [B,16], [300,100] -> [B,2,3,120], in operator units."""
    changes = y[:, :1]-y[:, 1:]
    views = (changes @ ops.T).reshape(len(y), 2, 3, 100)
    selected = views.gather(-1, pts[:, None, None].expand(-1, 2, 3, -1))
    return selected[..., R]-selected[..., L]


def signs(raw: torch.Tensor, points: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
    """Compute exact original-coordinate signs in float64 from integral micro-units."""
    if raw.dtype != torch.int64 or ops.dtype != torch.int64:
        raise ValueError('expected integer teacher and 12x operators')
    d = field_gaps(raw.double(), points, ops.double())
    preferred = points[:, R] < points[:, L]
    return 2.*((d > 0) | ((d == 0) & preferred[:, None, None])).float()-1.


def objective(pred: torch.Tensor, target: torch.Tensor, points: torch.Tensor,
              labels: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
    """Combine E41 spatial loss and logistic ranking on all six change queries."""
    gaps = field_gaps(pred, points, ops)
    return cost(pred, target) + .15*F.softplus(-labels*gaps/.15).mean()
