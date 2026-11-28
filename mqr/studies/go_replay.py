"""A bounded byte-packed reservoir of paired two-observation Go rule feedback."""
import random

import torch
from mqr.go_research import RuleBatch


class PackedPairReplay:
    """Keep uniform historical pairs; preserve binary board planes and all float metadata."""
    def __init__(self, pairs: int, seed: int):
        if pairs<1:
            raise ValueError("positive pair capacity required")
        self.capacity=pairs
        self.seen=0
        self.rng=random.Random(seed)
        self.planes=torch.empty(2,2*pairs,38,dtype=torch.uint8)
        self.meta=torch.empty(2,2*pairs,6)
        self.query=torch.empty(2*pairs,dtype=torch.uint8)
        self.label=torch.empty_like(self.query)

    @property
    def tensor_bytes(self):
        return sum(v.numel()*v.element_size() for v in (self.planes,self.meta,self.query,self.label))

    def add_pair(self, batch: RuleBatch):
        if batch.features.shape!=(2,2,306) or batch.features.dtype!=torch.float32:
            raise ValueError("expected two float32 observations of a pair of 10x10 boards")
        bits=batch.features[:,:,:300]
        if not ((bits==0)|(bits==1)).all() or not torch.isfinite(batch.features[:,:,300:]).all():
            raise ValueError("invalid Go history planes or metadata")
        if (batch.queries<0).any() or (batch.queries>=100).any() or not ((batch.labels==0)|(batch.labels==1)).all():
            raise ValueError("invalid Go feedback")
        self.seen+=1
        slot=self.seen-1 if self.seen<=self.capacity else self.rng.randrange(self.seen)
        if slot>=self.capacity:
            return
        index=slice(2*slot,2*slot+2)
        padded=torch.nn.functional.pad(bits.byte(),(0,4)).reshape(2,2,38,8)
        self.planes[:,index]=(padded<<torch.arange(8,dtype=torch.uint8)).sum(-1).byte()
        self.meta[:,index]=batch.features[:,:,300:]
        self.query[index]=batch.queries
        self.label[index]=batch.labels

    def get(self,pairs):
        if not pairs or min(pairs)<0 or max(pairs)>=min(self.seen,self.capacity):
            raise ValueError("unpopulated pair index")
        index=[2*i+j for i in pairs for j in (0,1)]
        packed=self.planes[:,index].unsqueeze(-1)
        bits=((packed>>torch.arange(8,dtype=torch.uint8))&1).flatten(2)[:,:,:300]
        return RuleBatch(torch.cat((bits.float(),self.meta[:,index]),2),self.query[index].long(),self.label[index].float())
