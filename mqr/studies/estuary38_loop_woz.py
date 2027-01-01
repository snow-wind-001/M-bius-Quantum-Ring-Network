"""Two real utterances, an orthogonal delay, and a differentiable Qwen3 writeback."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


def quarter(h: torch.Tensor) -> torch.Tensor:
    """Unitary quarter-turn on two adjacent 2D subspaces, [...,4]."""
    a,b = h.chunk(2,dim=-1)
    return torch.cat((-b,a),dim=-1)


@dataclass
class Readout:
    """Public inputs only. query[i] is the frozen two-order normalized logit contrast."""
    query: torch.Tensor
    cue: torch.Tensor
    rate: torch.Tensor
    cap: torch.Tensor
    engine: object

    def score(self, pairs: torch.Tensor, theta: torch.Tensor, mode: str) -> tuple:
        """One score per [B,2] pair with independent [B,11] parameters."""
        if pairs.ndim != 2 or pairs.shape[1]!=2 or theta.shape!=(len(pairs),11):
            raise ValueError('Expected [n,2] sentence indices and [n,11] parameters')
        before,after = pairs.unbind(1)
        u = torch.stack((self.query[before].tanh(),self.cue[before]),dim=1)
        # First write, then read from the ring at the next tick.
        h1 = torch.cat((u,torch.zeros_like(u)),1)
        gate = (h1[:,:2]*theta[:,:2]).sum(1).tanh()
        magnitude = torch.minimum(4/self.rate[after],self.cap[after])*gate
        if mode=='live':
            delta = self.engine.response(after,magnitude)
        elif mode=='linear':
            delta = self.rate[after]*magnitude
        elif mode=='cut':
            delta = torch.zeros_like(gate)
        else:
            raise ValueError('Path')
        v = torch.stack(((self.query[after]+.25*delta).tanh(),self.cue[after]),1)
        # Only the delayed 4D ring reaches the final classifier.
        h2 = quarter(h1)+torch.cat((v,torch.zeros_like(v)),1)
        h3 = quarter(h2)
        a,b = h3.chunk(2,1)
        a = -a
        cross = (a[:,:,None]*b[:,None,:]).flatten(1)
        feats = torch.cat((torch.ones_like(a[:,:1]),a,b,cross),1)
        return (feats*theta[:,2:]).sum(1),magnitude,delta


def initial(n: int,device: str) -> torch.Tensor:
    t = torch.zeros(n,11,device=device)
    t[:,:2] = .1
    return t


def classify(z: torch.Tensor) -> torch.Tensor:
    return torch.where(z>0,1,-1)


class Online:
    """Independent Adam histories and finite-step backtracking per student.

    Anchors are paid teaching examples only. Every candidate is evaluated with
    the same nonlinear path and corresponding learned parameters before approval.
    """
    def __init__(self, reader: Readout, path: str, n: int, protect: bool=True) -> None:
        self.reader,self.path,self.protect = reader,path,protect
        self.theta = initial(n,reader.query.device)
        self.m = torch.zeros_like(self.theta)
        self.v = torch.zeros_like(self.theta)
        self.t = torch.zeros_like(self.theta[:,:1])
        self.saved = []
        self.pending = None
        self.seen = []

    def decide(self, pairs: torch.Tensor) -> torch.Tensor:
        if self.pending is not None:
            raise RuntimeError('Previous feedback is pending')
        theta = self.theta.detach().requires_grad_()
        z,pulse,change = self.reader.score(pairs,theta,self.path)
        self.pending = theta,z,pairs,pulse.detach(),change.detach()
        return classify(z.detach())

    def update(self, labels: torch.Tensor) -> dict:
        if self.pending is None:
            raise RuntimeError('No prior prediction')
        theta,z,pairs,pulse,change = self.pending
        if labels.shape!=z.shape or not (labels.abs()==1).all():
            raise ValueError('One binary label per student')
        grad, = torch.autograd.grad(F.softplus(-labels*z).sum(),theta)
        self.pending = None
        return self.commit(grad,pairs,labels,pulse,change)

    @torch.no_grad()
    def commit(self, grad, pairs, labels, pulse, change) -> dict:
        m = .9*self.m+.1*grad
        v = .999*self.v+.001*grad.square()
        t = self.t+1
        step = -.12*m/(1-.9**t)/((v/(1-.999**t)).sqrt()+1.e-8)
        if not (torch.isfinite(step).all() and torch.isfinite(change).all()):
            raise ArithmeticError('Nonfinite gradient')
        factor = torch.ones_like(t)
        floor = torch.zeros_like(t)
        if self.saved:
            valid = torch.zeros_like(t,dtype=torch.bool)
            for f in (1.,.5,.125):
                candidate = self.theta+f*step
                slack = self.slack(candidate)
                accept = (~valid)&(slack>=-1.e-6)
                factor = torch.where(accept,f,factor)
                valid |= accept
                if valid.all():
                    break
            factor = torch.where(valid,factor,0.)
        theta = self.theta+factor*step
        if self.saved:
            floor = self.slack(theta)
            if floor.min() < -1.e-6:
                raise ArithmeticError('Infeasible old behavior')
        self.m,self.v,self.t = [torch.where(factor>0,new,old) for new,old in
                               ((m,self.m),(v,self.v),(t,self.t))]
        self.theta = theta
        if self.protect:
            self.seen.append((pairs.clone(),labels.clone()))
        return dict(factor=factor[:,0],norm=(factor*step).norm(dim=1),
                    pulse=pulse.abs(),change=change.abs(),floor=floor[:,0],
                    feedback_grad=grad[:,:2].norm(dim=1))

    def slack(self, candidate: torch.Tensor) -> torch.Tensor:
        p,y,m,valid = map(torch.cat,zip(*self.saved))
        rows = candidate.repeat(len(self.saved),1)
        z = self.reader.score(p,rows,self.path)[0]
        return torch.where(valid,z*y-m,torch.inf).view(len(self.saved),-1).amin(0)[:,None]

    @torch.no_grad()
    def seal(self) -> int:
        if self.pending is not None:
            raise RuntimeError('Feedback still pending')
        if not self.seen:
            return 0
        p,y = map(torch.cat,zip(*self.seen))
        rows = self.theta.repeat(len(self.seen),1)
        margin = y*self.reader.score(p,rows,self.path)[0]
        n = len(self.theta)
        chosen = torch.where(margin>1.e-5,margin,torch.inf).view(-1,n).argmin(0)
        i = chosen*n+torch.arange(n,device=p.device)
        self.seen.clear()
        valid = margin[i]>1.e-5
        self.saved.append((p[i],y[i],.5*margin[i],valid))
        return int(valid.sum())
