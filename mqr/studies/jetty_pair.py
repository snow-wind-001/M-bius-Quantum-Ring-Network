"""A role-exchange prior, second Qwen injection and a finite-budget publication check."""
from __future__ import annotations

from dataclasses import dataclass
import re

import torch
from torch.nn import functional as F

from mqr.studies.jetty_loop import Student
from mqr.studies.relay_feedback import LAST, Segment


def opposite(text: str) -> str:
    """Simultaneously swap mentions. No verb lexicon or label orientation is supplied."""
    return re.sub(r'\b(blue|red)\b', lambda m: 'red' if m[0]=='blue' else 'blue', text)


class SecondPulse:
    """Calibrate on an empty choice prompt, then always recompute layers 11–28."""
    def __init__(self, model, tokenizer, prompt: str, ids: list[int]):
        self.part = Segment.build(model.model, tokenizer, [prompt], LAST)
        self.base = model.model
        self.rows = model.lm_head.weight[ids].detach()
        i = torch.zeros(1,dtype=torch.long,device=model.device)
        dx = torch.zeros_like(self.part.x,requires_grad=True)
        y = self.part.forward(self.base,i,dx)
        self.relative = float((y.detach()-self.part.ref).norm()/self.part.ref.norm())
        ab = F.linear(y,self.rows)
        grad, = torch.autograd.grad((ab[:,1]-ab[:,0]).sum(),dx)
        self.unit = F.normalize(grad)
        self.cap = .12*self.part.x.norm()
        self.rate = grad.norm()
        if self.relative>1.e-4 or not self.rate>0:
            raise ArithmeticError('Invalid adapter calibration')

    def __call__(self, score: torch.Tensor) -> torch.Tensor:
        strength = self.cap*torch.tanh(score/(self.cap*self.rate))
        dx = torch.cat([strength,-strength])[:,None]*self.unit
        idx = torch.zeros(len(dx),dtype=torch.long,device=dx.device)
        ab = F.linear(self.part.forward(self.base,idx,dx),self.rows)
        p,n = (ab[:,1]-ab[:,0]).chunk(2)
        return (p-n)*.5


class Paired(Student):
    """No recoding of target colors. Enforce a sign change by swapping raw input."""
    def __init__(self, seeds: list[int], width: int, swap: torch.Tensor, decoder=None):
        super().__init__(seeds,width)
        self.swap = swap
        self.decoder = decoder

    def forward(self, text, idx, mail, sender, q, mode):
        if mode not in ('double','single','simple','relay','bypass','cut','sever'):
            raise ValueError('Unsupported paired arm')
        inner = {'simple':'direct','relay':'direct','bypass':'copy','cut':'cut','sever':'cut'}
        repeat = lambda x: torch.cat([x,x])
        s,h,path = super().forward(text,repeat(idx),repeat(mail),repeat(sender),
                                   torch.cat([q,self.swap[q]]),inner.get(mode,'live'))
        a,b = s.chunk(2)
        answer = (a-b)*.5
        if mode in ('double','relay','sever'):
            answer = self.decoder(answer)
        return answer,h[:len(q)],None if path is None else tuple(t[:len(q)] for t in path)


@dataclass
class Check:
    """Sequential test of reuse vs a local flip. Zero-evidence calls still count."""
    symmetric: bool = False
    paid: int = 0
    net: int = 0
    validating: bool = False
    choice: int | None = None

    def settle(self, support: int) -> None:
        if self.paid>=8 or self.choice is not None or support not in (-1,0,1):
            raise ValueError('Invalid or repeated settlement')
        self.paid += 1
        self.net += support
        if self.net >= 2:
            self.choice = 0
        elif self.net <= -2 and (self.symmetric or (self.validating and support<0)):
            self.choice = 1
        self.validating = self.net<=-2

