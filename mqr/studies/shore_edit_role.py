"""Supplementary role test. Shared ridge probes receive no private digits."""
from __future__ import annotations

from math import sqrt

import torch
from torch.nn import functional as F

from mqr.studies.shore_edit import WindowEdit


def ridge(features: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Sign of held-out ridge scores from a labelled prefix of [N,D] features."""
    n = len(y)
    x = F.normalize(features.double(), dim=1)
    gram = x[:n] @ x[:n].T
    beta = torch.linalg.solve(gram+.01*torch.eye(n, device=x.device), y.double())
    return (x[n:] @ x[:n].T @ beta) > 0


def endpoints(editor: WindowEdit, x: torch.Tensor, mask: torch.Tensor) -> tuple:
    """Identify the earliest and latest activated token spans from frozen factors."""
    a, b = editor.right.chunk(2, 1)
    z = F.normalize(x, dim=-1)
    one = F.linear(z, b).masked_fill(~mask[:, :, None], 0.)
    two = (F.linear(z[:, :-1], a)+one[:, 1:])/sqrt(2.)
    two = two.masked_fill(~(mask[:, 1:] & mask[:, :-1])[:, :, None], 0.)
    two = F.pad(two, (0, 0, 1, 0))
    rows = torch.where((one.amax(-1) >= two.amax(-1))[:, :, None], one, two)
    hits = (rows.amax(-1) >= .95).long()
    rows = rows*hits[:, :, None]
    batch = torch.arange(len(x), device=x.device)
    return rows[batch, hits.argmax(1)], rows[batch, x.size(1)-1-hits.flip(1).argmax(1)]
