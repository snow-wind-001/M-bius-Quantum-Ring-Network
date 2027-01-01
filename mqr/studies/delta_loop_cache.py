"""Memoization for frozen, odd, deterministic responses at evaluation time only."""
from __future__ import annotations

import torch


class ExactOddCache:
    """Reuse identical magnitudes and color exchanges. No rounding, interpolation or cross-model use."""
    def __init__(self, base):
        self.base = base
        self.endpoints = base.endpoints
        self.cache = {}
        self.requested = 0

    def response(self, q: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() or gate.requires_grad:
            return self.base.response(q,gate)
        if not torch.isfinite(gate).all():
            raise ArithmeticError('Invalid context strength')
        self.requested += len(gate)
        keys = list(zip((q-q%2).tolist(),gate.abs().tolist()))
        wanted = list(dict.fromkeys(k for k in keys if k not in self.cache))
        if wanted:
            a,b = zip(*wanted)
            values = self.base.response(q.new_tensor(a),gate.new_tensor(b))
            self.cache.update(zip(wanted,values.tolist()))
        sign = torch.where(((q%2)==1)^(gate<0),-1.,1.)
        return gate.new_tensor([self.cache[k] for k in keys])*sign

