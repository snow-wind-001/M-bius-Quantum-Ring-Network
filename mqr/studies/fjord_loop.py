"""Two actual state-conditioned decoder calls per episode, with a shared trainable title gate."""

from __future__ import annotations

import torch
from torch import nn

ARMS = ('live', 'direct', 'fixed', 'blind', 'lock', 'plain', 'first', 'second', 'reset', 'sign', 'soft')
START = (0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0)
RATE = (0.24, 0.25, 0.26, 0.15, 0.31, 0.12, 0.12, 0.12)


def quarter(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((-x[..., 1], x[..., 0]), -1)


def integrate(values: torch.Tensor, plain: bool = False) -> torch.Tensor:
    """16 [signed mass, mass] writes. The addresses are in the co-rotating frame."""
    messages = torch.unbind(values, dim=-2)
    state = torch.zeros_like(messages[0])
    for i, pair in enumerate(messages):
        if plain:
            state = state + pair
        else:
            write = quarter(pair) if (i + 1) % 2 else pair
            if (i + 1) % 4 >= 2:
                write = -write
            state = quarter(state) + write
    if len(messages) != 16:
        raise ValueError('Expected sixteen writes per address')
    return state


class Loop(nn.Module):
    """Independent parameter rows. No example can normalize or influence another row."""

    def __init__(self, n: int):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor(START).repeat(n, 1))
        self.register_buffer('history', torch.zeros_like(self.theta))
        self.register_buffer('rate', torch.tensor(RATE))

    def write(self, text, box: torch.Tensor, p: torch.Tensor, route: torch.Tensor, mode: str) -> tuple:
        """[N, 2, 16, 2] title and body IDs. Route weights are [N, 2]."""
        raw = text.header[box[..., 0]]
        value = 1.0 - 2.0 * box[..., 1].float()
        blend = p[:, 0, None, None].sigmoid()
        score = blend * raw[..., 0] + (1 - blend) * raw[..., 1]
        density = torch.sigmoid(7 * score).mean(-1, keepdim=True)
        mix = torch.sigmoid(p[:, 1, None, None] + p[:, 2, None, None] * (0.42 - density) * 6)
        soft = torch.tanh(7 * score)
        if mode == 'sign':
            mix = torch.zeros_like(mix)
        if mode == 'soft':
            mix = torch.ones_like(mix)
        gain = 5 * torch.exp(0.45 * p[:, 3, None, None].tanh())
        logits = gain * (mix * score + (1 - mix) * soft)
        # Route into the new state before accumulation, without seeing any target field.
        mass = logits.softmax(-1) * route[..., None]
        state = integrate(torch.stack((value * mass, mass), -1), plain=mode == 'plain').sum(1)
        return state[:, 0] / state[:, 1].clamp_min(1.0e-8), mix[:, :, 0]

    def forward(
        self,
        text,
        idx: torch.Tensor,
        mail: torch.Tensor,
        cue: torch.Tensor,
        mode: str,
        pair: bool = False,
    ) -> tuple:
        """Return action logits [N] or both final roles [N,2], plus diagnostics."""
        if mode not in ARMS or mail.shape != (len(idx), 2, 2, 16, 2) or cue.shape != (len(idx), 3):
            raise ValueError('Invalid intervention, episode or cue')
        p = self.theta[idx]
        if mode == 'reset':
            p = torch.zeros_like(p) + p.new_tensor(START)
        w = p if mode != 'lock' else torch.zeros_like(p)
        source, q, r = cue.unbind(-1)
        initial = torch.stack((1 - source, source), 1).float()
        h, mix1 = self.write(text, mail[:, 0], w, initial, mode)
        g1 = torch.tanh((2.3 * torch.exp(0.65 * p[:, 5].tanh())) * h)
        if mode == 'blind':
            back = torch.zeros_like(g1)
        else:
            a = mode if mode in ('direct', 'fixed') else ('direct' if mode == 'first' else 'live')
            back = text.response(q, g1, a)
        # One orthogonal delay takes the first language result to the second set of writes.
        if mode != 'plain':
            back = quarter(torch.stack((back, torch.zeros_like(back)), -1))[:, 1]
        z = torch.tanh(2.5 * p[:, 4] * back)
        route = 0.5 * torch.stack((1 + z, 1 - z), 1)
        y, mix2 = self.write(text, mail[:, 1], w, route, mode)
        g2 = torch.tanh(2.3 * torch.exp(0.65 * p[:, 6].tanh()) * y)
        b = mode if mode in ('direct', 'fixed') else ('direct' if mode == 'second' else 'live')
        scale = -torch.exp(0.75 * p[:, 7].tanh())
        if pair:
            response = text.response(torch.cat((r, r ^ 2)), g2.repeat(2), b)
            logits = scale[:, None] * response.reshape(2, -1).T
        else:
            logits = scale * text.response(r, g2, b)
        return logits, dict(h=h, g1=g1, back=back, z=z, y=y, g2=g2, mix1=mix1, mix2=mix2)

    @torch.no_grad()
    def step(self, gradient: torch.Tensor, informative: torch.Tensor) -> torch.Tensor:
        """Diagonal AdaGrad per student. An inconclusive paid action leaves all state unchanged."""
        if gradient.shape != self.theta.shape or informative.shape != (len(self.theta),):
            raise ValueError('Mismatched student updates')
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Invalid gradient')
        v = gradient * informative[:, None]
        self.history.add_(v.square())
        old = self.theta.clone()
        self.theta.sub_(self.rate * v / torch.sqrt(self.history + 1.0e-4)).clamp_(-4.0, 4.0)
        return (self.theta - old).norm(dim=1)
