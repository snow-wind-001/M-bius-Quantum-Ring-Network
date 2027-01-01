"""Simultaneous vocabulary margins before the shared, positive final RMS scale."""
from __future__ import annotations

import torch


def step(raw: torch.Tensor, response: torch.Tensor, targets: torch.Tensor,
         margin: torch.Tensor) -> torch.Tensor:
    """Smallest nonnegative scale along each fixed direction, assuming strict exposure.

    Raw numerators and direction responses [B,V], target indices and margins [B].
    """
    if (raw.shape!=response.shape or raw.ndim!=2 or targets.shape!=(len(raw),)
            or margin.shape!=targets.shape or not torch.isfinite(margin).all() or (margin<=0).any()
            or not torch.isfinite(raw).all() or not torch.isfinite(response).all()):
        raise ValueError('Invalid score input')
    ref = targets[:,None]
    gain = response.gather(1,ref)-response
    gain.scatter_(1,ref,1.)
    if (gain<=0).any():
        raise ValueError('Non-positive response gap')
    deficit = raw-raw.gather(1,ref)+margin[:,None]
    deficit.scatter_(1,ref,0.)
    return (deficit/gain).amax(1)

