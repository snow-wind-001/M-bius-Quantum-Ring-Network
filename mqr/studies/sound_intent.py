"""Build a signed query from two color swaps and two answer-order swaps."""
from __future__ import annotations

import torch


def signed_order(scores: torch.Tensor) -> torch.Tensor:
    """Return one signed margin for every adjacent pair's two members [2T,2,2]."""
    if (scores.ndim!=3 or scores.shape[1:]!=(2,2) or scores.size(0)%2
            or not torch.isfinite(scores).all()):
        raise ValueError('Both swaps and both answer orders required')
    gap = scores[:,:,0]-scores[:,:,1]
    color = .5*(gap[:,0]-gap[:,1])
    reverse = torch.arange(len(color),device=color.device)^1
    return .5*(color-color[reverse])
