"""E20. A ring-controlled, differentiable exchange of answer-order contexts in Qwen3."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from mqr.studies.jetty_loop import Student, read_mail, transport
from mqr.studies.relay_feedback import Segment, START, LAST


def interpolate(a: torch.Tensor, b: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
    """Interpolate [N,...] equally long prefix states at signed coordinates [N]."""
    if a.shape!=b.shape or control.shape!=(len(a),):
        raise ValueError('One control per paired context')
    t = control.view(-1,*([1]*(a.ndim-1)))
    return .5*((a+b)+t*(a-b))


class PairedKeys:
    """Recompute the final key in each layer. Do not share mutable cache between steps."""
    def __init__(self, prefix: dict, index: torch.Tensor, gate: torch.Tensor):
        self.prefix,self.index,self.gate = prefix,index,gate

    def update(self, k: torch.Tensor, v: torch.Tensor, layer: int, kwargs: dict) -> tuple:
        i = self.index
        return tuple(torch.cat((interpolate(x[i],x[i+1],self.gate),now),dim=-2)
                     for x,now in zip(self.prefix[layer],(k,v)))


def contrast(values: torch.Tensor) -> torch.Tensor:
    """One contrast per color order. Input is [Q,2] with opposite options in column 1."""
    if values.ndim!=2 or values.size(1)!=2 or len(values)%2:
        raise ValueError('Missing color or answer swap')
    gap = (values[:,0]-values[:,1])*.5
    return (gap-gap[torch.arange(len(values),device=values.device)^1])*.5


@dataclass
class Interface:
    segment: Segment
    base: torch.nn.Module
    axis: torch.Tensor
    endpoints: torch.Tensor

    @classmethod
    @torch.no_grad()
    def create(cls, model, tokenizer, prompts: list[str], ids: list[int]) -> Interface:
        """For each instruction supply two complete pretokenized option orders."""
        if len(prompts)%4 or len(ids)!=2:
            raise ValueError('Two questions with two orders each required')
        seg = Segment.build(model.model,tokenizer,prompts,LAST)
        if (not torch.equal(seg.positions[::2],seg.positions[1::2]) or
                not torch.equal(seg.mask[::2],seg.mask[1::2])):
            raise ValueError('Swapped options must preserve token lengths')
        axis = model.lm_head.weight[ids[0]]-model.lm_head.weight[ids[1]]
        return cls(seg,model.model,axis,contrast((seg.ref@axis).reshape(-1,2)))

    def pulse(self, q: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Control both the last token at block 10 and the two frozen prefix KV banks."""
        part = self.segment
        i = 2*q
        x = interpolate(part.x[i],part.x[i+1],gate)[:,None]
        pos = part.positions[i]
        rope = self.base.rotary_emb(x,pos)
        kv = PairedKeys(part.prefix,i,gate)
        mask = part.mask[i]
        for j in range(START,LAST):
            x = self.base.layers[j](x,attention_mask=mask,position_ids=pos,
                                    past_key_values=kv,position_embeddings=rope)
        return self.base.norm(x)[:,0]@self.axis

    def response(self, q: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Exact first derivative for a frozen, batch-separable response, in small chunks."""
        if not (torch.is_grad_enabled() and gate.requires_grad):
            return torch.cat([self.both(a,b) for a,b in zip(q.split(96),gate.split(96))])
        answers = []
        for a,g in zip(q.split(8),gate.split(8)):
            v = g.detach().requires_grad_()
            ans = self.both(a,v)
            slope, = torch.autograd.grad(ans.sum(),v)
            answers.append(ans.detach()+slope*(g-g.detach()))
        return torch.cat(answers)

    def both(self, q: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Odd in both the gate and swapping the two color names."""
        a,b,c,d = self.pulse(torch.cat((q,q,q^1,q^1)),torch.cat((gate,-gate,gate,-gate))).chunk(4)
        return .25*((a-b)-(c-d))


class Coupled(Student):
    """[N] mailbox state enters Qwen. Its contrast returns through a one-step delay."""
    def __init__(self, seeds: list[int], width: int):
        super().__init__(seeds,width)
        # Learn global sign and strength per student from paid decisions only.
        self.w = torch.nn.Parameter(self.w[:,:1].clone())
        self.read = torch.nn.Parameter(torch.zeros(len(seeds)))

    def forward(self, text, idx, mail, sender, q, mode: str) -> tuple:
        if mode not in ('live','fixed','order','direct','zero','swap','even'):
            raise ValueError('Unknown intervention')
        beta = self.masses(text)[idx]
        if mode=='even':
            beta = torch.ones_like(beta)
        h = read_mail(mail,sender,beta,text.value)
        gate = torch.tanh((.5+F.softplus(1+self.gain[idx]))*h)
        if mode=='fixed':
            q = torch.zeros_like(q)
        elif mode=='order':
            q = q%2
        elif mode=='swap':
            q = q^1
        if mode=='zero':
            response = torch.zeros_like(gate)
        elif mode=='direct':
            response = gate*text.adapter.endpoints[q]
        else:
            response = text.adapter.response(q,gate)
        write = torch.stack((response,torch.zeros_like(response)),dim=1)
        delayed = transport(write,1)
        return self.read[idx]*delayed[:,1],h,(gate,delayed,response)

