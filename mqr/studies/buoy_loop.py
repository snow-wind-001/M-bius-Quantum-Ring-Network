"""Frozen Transformer interventions. Each state write at word i affects only later words."""
from __future__ import annotations

import re

import torch
from torch.nn import functional as F

PATHS = ('base','write','local','late')


def phase(x: torch.Tensor) -> torch.Tensor:
    """Apply identical quarter turns to each pair of hidden axes."""
    return torch.stack((-x[...,1::2],x[...,::2]),dim=-1).flatten(-2)


def shift(x: torch.Tensor, row: torch.Tensor, col: torch.Tensor, lag: int) -> torch.Tensor:
    """Write a word, rotate and read at a later word, with reset between sentences."""
    if lag<1:
        raise ValueError('Causal delay required')
    moved = torch.zeros_like(x)
    mask = row[lag:]==row[:-lag]
    previous = x[row[:-lag][mask],col[:-lag][mask]]
    for _ in range(lag):
        previous = phase(previous)
    moved[row[lag:][mask],col[lag:][mask]] = previous
    return moved


@torch.no_grad()
def intervene(model, tokenizer, texts: list[str], strength: float = .12) -> tuple:
    """Return blocks 14/22 and three differences at 22, shape [sum(words),5,1024].

    A reference copy is always unmodified. In the other copies release the first
    pulse after block 10. Restore the clean stream at block 18, transmitting only
    a delayed write from an earlier word. No cross-text attention or KV reuse.
    """
    t = tokenizer(texts,padding=True,add_special_tokens=False,return_tensors='pt',return_offsets_mapping=True)
    ends = t.pop('offset_mapping')[:,:,1]
    rows,cols,n = [],[],[]
    for j,text in enumerate(texts):
        stop = [m.end() for m in re.finditer(r'[^\W\d_]+',text)]
        hit = ends[j,:,None]>=torch.tensor(stop)
        if not stop or not hit.any(0).all():
            raise ValueError('Empty query')
        c = hit.long().argmax(0).tolist()
        if len(set(c))!=len(c):
            raise ValueError('Ambiguous token boundaries')
        rows.extend([j]*len(c))
        cols.extend(c)
        n.append(len(c))
    device = model.device
    row,col = [torch.tensor(u,device=device) for u in (rows,cols)]
    mask = t['attention_mask']
    t['position_ids'] = (mask.long().cumsum(1)-1).masked_fill(mask==0,0)
    args = {k:v.to(device).repeat(4,1) for k,v in t.items()}
    record = {}
    def pulse(x, prev, lag):
        return strength*x.norm(dim=-1,keepdim=True)*shift(F.normalize(prev,dim=-1),row,col,lag)
    def inject(_,args,z):
        base = z[:len(texts)]
        change = pulse(base,base,1)
        record['first'] = change
        return torch.cat((base,base+change,base+change,base+change))
    def mid(_,args,z):
        record['word'] = z[row,col]
    def write(_,args,z):
        base,live,local,late = z.chunk(4)
        response = live-base
        record['delta'] = response[row,col].norm(dim=-1)
        return torch.cat((base,base+pulse(base,response,1),base+pulse(base,record['first'],1),
                          base+pulse(base,late-base,2)))
    def finish(_,args,z):
        base,live,local,late = z.chunk(4)
        diff = [(x-base)[row,col] for x in (live,local,late)]
        record['read'] = torch.stack([record['word'],base[row,col],*diff],dim=1)
    hooks = []
    try:
        for i,f in [(9,inject),(13,mid),(17,write),(21,finish)]:
            hooks.append(model.model.layers[i].register_forward_hook(f))
        model.model(**args,use_cache=False,return_dict=True)
        read = record['read']
        if not torch.isfinite(read).all():
            raise ArithmeticError('Invalid loop activations')
        return F.normalize(read,dim=-1).half().cpu().numpy(),n,float(record['delta'].mean())
    finally:
        for hook in hooks:
            hook.remove()

