"""Shared spatial estimator on causally read board snapshots, independent of the examiner."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

WIDTH = 48
SYMMETRY = np.stack([np.rot90(a, k).ravel() for a in
                     (np.arange(100).reshape(10, 10), np.arange(100).reshape(10, 10).T)
                     for k in range(4)]).copy()


class Residual(nn.Module):
    """Normalize each point across channels so different boards never share state."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv2d(WIDTH, WIDTH, 3, padding=1) for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in self.layers)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for norm, layer in zip(self.norms, self.layers, strict=True):
            z = norm(y.permute(0, 2, 3, 1))
            y = layer(self.act(z).permute(0, 3, 1, 2))
        return x + .5*y


class Spatial(nn.Module):
    """[N,3,C,10,10] causal features -> [N,3,100] approximate black ownership."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(32, WIDTH, 3, padding=1)
        self.blocks = nn.Sequential(*(Residual() for _ in range(5)))
        self.out = nn.Sequential(nn.Conv2d(WIDTH, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.blocks(self.stem(x.reshape(-1, 32, 10, 10)))
        return torch.tanh(self.out(y)).reshape(len(x), 3, 100)


def cost(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Penalize absolute ownership, temporal errors, and spatially centered changes."""
    e = pred-target
    d = e[:, :1]-e[:, 1:]
    def smooth(a: torch.Tensor) -> torch.Tensor:
        return ((a.square()+.0025).sqrt()-.05).mean()
    return smooth(e)+smooth(d)+.5*smooth(d-d.mean(-1, keepdim=True))


def adapt(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Equal channel count for static, full tape, and held-weight intervention."""
    if mode == 'full':
        return x
    z = x.clone()
    if mode == 'static':
        z[:, :, 16:] = z[:, :, :16]
    elif mode == 'cut':
        z[:, :, 16:] = 0.
    else:
        raise ValueError(mode)
    return z


def transform(x: torch.Tensor, y: torch.Tensor, index: torch.Tensor) -> tuple:
    """Apply the same permutation [batch,100] to each time, channel and target."""
    a = x.flatten(2, 4).reshape(len(x), -1, 100)
    b = a.gather(-1, index[:, None].expand(-1, a.shape[1], -1))
    t = y.gather(-1, index[:, None].expand(-1, 3, -1))
    return b.reshape(x.shape), t


@torch.no_grad()
def infer(net: Spatial, x: torch.Tensor, orbit: bool = True) -> torch.Tensor:
    """Restore D4 outputs to physical coordinates before averaging; [N,3,100]."""
    if not orbit:
        return net(x)
    ids = torch.as_tensor(SYMMETRY, device=x.device)
    inv = torch.as_tensor(SYMMETRY.argsort(1), device=x.device)
    flat = x.reshape(len(x), 3, 32, 100)
    return torch.stack([net(flat[..., p])[..., q] for p, q in zip(ids, inv, strict=True)]).mean(0)
