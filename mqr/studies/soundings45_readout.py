"""E45. Antisymmetric change estimates on a frozen ring-derived spatial field."""
from __future__ import annotations

import torch
from torch import nn

from mqr.studies.strait41_space import Spatial


@torch.no_grad()
def features(net: Spatial, x: torch.Tensor) -> torch.Tensor:
    """[B,3,32,10,10] -> frozen [B,3,49,10,10] endpoint representations."""
    h = net.blocks(net.stem(x.reshape(-1,32,10,10)))
    base = torch.tanh(net.out(h))
    return torch.cat((torch.tanh(.3*h),base),1).reshape(len(x),3,49,10,10)


class Difference(nn.Module):
    """Compare two frozen 49-channel maps, sharing weights in both directions."""

    def __init__(self, mode: str):
        super().__init__()
        if mode not in ('pair','point'):
            raise ValueError('mode must be pair or point')
        self.mode = mode
        self.net = nn.Sequential(nn.Conv2d(98,24,1), nn.SiLU(), nn.Conv2d(24,24,3,padding=1),
                                 nn.SiLU(), nn.Conv2d(24,1,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def correction(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Equal [N,49,10,10] endpoint batches -> antisymmetric [N,100] residuals."""
        if a.shape != b.shape or a.ndim != 4 or a.shape[1:] != (49,10,10):
            raise ValueError('unmatched features')
        first = torch.cat((a,b))
        second = torch.cat((b,a)) if self.mode=='pair' else first
        raw = self.net(torch.cat((first,second),1))
        values = torch.tanh(raw).reshape(2,len(a),100)
        return .5*(values[0]-values[1])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """[B,3,49,10,10] -> the level and two reconstructed endpoints [B,3,100]."""
        if h.ndim != 5 or h.shape[1:] != (3,49,10,10):
            raise ValueError('three endpoint maps required')
        a = h[:,:1].expand(-1,2,-1,-1,-1).reshape(-1,49,10,10)
        b = h[:,1:].reshape_as(a)
        adjustment = self.correction(a,b).reshape(len(h),2,100)
        raw = h[:,:,-1].reshape(len(h),3,100)
        return torch.cat((raw[:,:1],raw[:,1:]-adjustment),1)


class FrozenReadout(nn.Module):
    """Freeze the board encoder while keeping the terminal map interface unchanged."""

    def __init__(self, base: Spatial, readout: Difference):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.readout = readout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(features(self.base,x))
