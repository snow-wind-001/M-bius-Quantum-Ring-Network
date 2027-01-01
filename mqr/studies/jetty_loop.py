"""E15. Trainable causal Qwen3 response and selective orthogonal delay memory."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from mqr.studies.buoy_loop import phase
from mqr.studies.relay_feedback import Segment, STOP


def transport(x: torch.Tensor, n: int) -> torch.Tensor:
    """Rotate successive pairs by n quarter turns, with exact inverse even for large n."""
    if x.size(-1)%2:
        raise ValueError('Pairs required')
    for _ in range(n%4):
        x = phase(x)
    return x


def read_mail(mail: torch.Tensor, sender: torch.Tensor, weight: torch.Tensor,
              value: torch.Tensor) -> torch.Tensor:
    """[B,T,3] → [B]. Closed form of the two running address sums and normalizers.

    Each event writes mass and signed value in the current rotating frame. The
    query selects a sender only after both memories have received every event.
    """
    address, header, msg = mail.unbind(-1)
    beta = torch.gather(weight, 1, header)
    write = torch.stack((beta*value[msg], beta), -1)
    mask = F.one_hot(address, 2).to(beta)
    state = transport(mask.transpose(1,2) @ write, mail.size(1))
    state = transport(state, -mail.size(1))
    pair = state.gather(1, sender[:, None, None].expand(-1, 1, 2))[:, 0]
    return pair[:,0] / pair[:,1].clamp_min(1.e-9)


@dataclass
class Text:
    heading: torch.Tensor
    value: torch.Tensor
    query: torch.Tensor
    part: Segment
    base: nn.Module
    diagnostics: dict

    @classmethod
    @torch.no_grad()
    def encode(cls, model, tokenizer, headers: tuple, mappings: tuple, questions: tuple) -> Text:
        """Calibrate on the first two *unlabelled* members of each text field only."""
        tokenizer.padding_side = 'left'
        strings = list(questions + mappings + headers)
        part = Segment.build(model.model, tokenizer, strings, STOP)
        ids = torch.arange(len(strings), device=model.device)
        x = part.forward(model.model, ids, torch.zeros_like(part.x))
        err = float((x-part.ref).norm()/part.ref.norm())
        if not err < 1.e-4 or len(mappings)!=2:
            raise ArithmeticError('Prefix reference is inconsistent')
        def center(a):
            return F.normalize(a-a[:2].mean(0))
        q, b, head = [center(a) for a in x.split([len(questions),2,len(headers)])]
        # Choose the most variable coordinate, without access to left/right outcomes.
        val = b[:, b[0].abs().argmax()].sign()
        if val[0]*val[1]!=-1:
            raise ArithmeticError('Indistinguishable messages')
        return cls(head, val, q, part, model.model,
                   dict(relative=err, mapping=val.tolist(), header_cos=(head@head[0]).tolist(),
                        query_cos=(q@q[0]).tolist()))

    def response(self, q: torch.Tensor, pulse: torch.Tensor) -> torch.Tensor:
        """Odd part of the actual layer 11–18 response. No result is cached after a step."""
        pos, neg = self.part.forward(self.base, q.repeat(2), torch.cat([pulse,-pulse])).chunk(2)
        return (pos-neg)/2


class Student(nn.Module):
    """Each row has an independent optimizer history and receives at most one bit."""
    def __init__(self, seeds: list[int], width: int):
        super().__init__()
        params = []
        for seed in seeds:
            rng = torch.Generator().manual_seed(seed)
            params.append(.03*torch.randn(5,width,generator=rng))
        self.w = nn.Parameter(torch.stack(params))
        self.gain = nn.Parameter(torch.zeros(len(seeds)))

    def masses(self, text: Text) -> torch.Tensor:
        """A bounded positive weight per key. No label is provided for these keys."""
        return torch.exp((self.w[:,0] @ text.heading.T).clamp(-6.,6.))

    def forward(self, text: Text, idx: torch.Tensor, mail: torch.Tensor, sender: torch.Tensor,
                q: torch.Tensor, mode: str) -> tuple:
        if mode not in ('live','cut','direct','copy','even','pure','fresh','mute'):
            raise ValueError(mode)
        beta = self.masses(text)[idx]
        if mode=='even':
            beta = torch.ones_like(beta)
        h = read_mail(mail, sender, beta, text.value)
        if mode=='mute':
            h = torch.zeros_like(h)
        _, direct, inject, write, read = self.w[idx].unbind(1)
        query = text.query[q]
        bypass = h*(direct*query).sum(1)
        if mode in ('cut','direct'):
            return bypass, h, None
        scale = .08*text.part.x[q].norm(dim=1)
        gamma = torch.sigmoid(self.gain[idx])
        dx = (gamma*scale*h)[:,None]*F.normalize(inject)
        delta = dx if mode=='copy' else text.response(q,dx)
        # Write the response into a fresh ring and consume it one clock tick later.
        # Orthogonal delay only. A matched read cancels this rotation exactly.
        delayed = transport(delta,1)
        signal = (delayed * transport(write,1)).sum(1)/scale.clamp_min(1.e-8)
        score = signal if mode=='pure' else bypass + signal*(query*read).sum(1)
        return score, h, (dx,delta,signal)


def loss(score: torch.Tensor, signed_evidence: torch.Tensor) -> torch.Tensor:
    """Negative log probability of observing the paid bit (5% error model).

    A zero marks identical predictions. In that case the likelihood does not
    depend on the routing score and its derivative is exactly zero.
    """
    return -torch.log(.05+.90*torch.sigmoid(score*signed_evidence))


class Online:
    """Row-local Adam. A zero-information receipt cannot move old momentum."""
    def __init__(self, model: Student, lr: float = .026):
        self.model, self.lr = model, lr
        self.steps = torch.zeros_like(model.gain)
        self.slots = [(torch.zeros_like(p), torch.zeros_like(p)) for p in model.parameters()]

    @torch.no_grad()
    def update(self, evidence: torch.Tensor) -> torch.Tensor:
        valid = evidence!=0
        self.steps.add_(valid)
        change = torch.zeros_like(self.steps)
        for (m,v),p in zip(self.slots, self.model.parameters()):
            if p.grad is None:
                continue
            dims = (len(valid),)+(1,)*(p.ndim-1)
            a, t = valid.view(dims), self.steps.clamp_min(1).view(dims)
            m.copy_(torch.where(a, .9*m+.1*p.grad, m))
            v.copy_(torch.where(a, .999*v+.001*p.grad.square(), v))
            dx = -self.lr*(m/(1-.9**t))/((v/(1-.999**t)).sqrt()+1.e-7)
            dx.masked_fill_(~a,0)
            p.add_(dx)
            change.add_(dx.square().reshape(len(valid),-1).sum(1))
        self.model.zero_grad(set_to_none=True)
        return change.sqrt()
