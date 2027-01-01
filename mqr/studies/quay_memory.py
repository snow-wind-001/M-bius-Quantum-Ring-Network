"""Append-only signed shared directions, with quantized table controls and text-only retrieval."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.loom_filter import D, WIDTH, unit

LIMIT = 36
MIN_DOT = .96


def text_key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalized soft 36-channel address. Norm cancels both softmax denominators."""
    if a.shape!=(WIDTH,) or b.shape!=(WIDTH,) or not np.isfinite([a,b]).all():
        raise ValueError('Two finite channel score vectors required')
    return unit(np.outer(np.exp(a-a.max()),np.exp(b-b.max())).ravel())


def pack(w: np.ndarray) -> np.ndarray:
    """[12] unit readout to 9 actual bytes. Code 63 is unused."""
    q = np.rint(31*unit(w)).astype(int)+31
    bits = ((q[:,None] >> np.arange(6)) & 1).astype('u1')
    return np.packbits(bits)


def unpack(blob: np.ndarray) -> np.ndarray:
    if blob.shape!=(9,) or blob.dtype!=np.uint8:
        raise ValueError('Expected nine packed bytes')
    q = np.unpackbits(blob).reshape(12,6) @ (1<<np.arange(6))
    if np.any(q==63):
        raise ValueError('Corrupt readout')
    return unit(q.astype(float)-31.)


@dataclass(frozen=True)
class Proposal:
    """Replaceable candidate. No update to the committed memory before acceptance."""
    version: int
    rows: np.ndarray
    codes: np.ndarray
    value: np.ndarray
    reuse: int
    forced: int


class Memory:
    """One signed index per block. Zero represents an empty block. No target replay."""

    def __init__(self, mode: str):
        if mode not in ('adaptive','small','fixed','nearest','packed'):
            raise ValueError(mode)
        self.mode = mode
        self.signed = mode not in ('packed','nearest')
        self.limit = 24 if mode=='small' else 48
        self.rows = np.empty((0,WIDTH if self.signed else D),dtype='i1')
        self.indices = np.empty((0,2),dtype='i1')
        self.keys = []

    @property
    def nbytes(self) -> int:
        return self.rows.nbytes+self.indices.nbytes

    def preview(self, w: np.ndarray) -> Proposal:
        """Compute the exact behavior of a hypothetical commit against the frozen prefix."""
        if w.shape!=(D,) or not np.isfinite(w).all() or len(self.keys)>=LIMIT:
            raise ValueError('Invalid readout or full lesson registry')
        n = len(self.keys)
        empty = np.empty(0,'i1')
        if self.mode=='nearest':
            q = np.rint(127*unit(w)).astype('i1')
            return Proposal(n,q[None],empty,unit(q.astype(float)),0,0)
        if self.mode=='packed':
            q = pack(w)
            return Proposal(n,q[None],empty,unpack(q),0,0)
        # A candidate may reuse a row it just added for its first block.
        additions = []
        ids = np.zeros(2,'i1')
        value = np.zeros((2,WIDTH))
        vectors = self.rows.astype(float)
        vectors /= np.linalg.norm(vectors,axis=1,keepdims=True)
        reuse = forced = 0
        for i,block in enumerate(w.reshape(2,WIDTH)):
            if np.linalg.norm(block)<1.e-12:
                continue
            target = unit(block)
            dot = vectors @ target
            best = int(np.argmax(np.abs(dot))) if len(dot) else None
            close = best is not None and abs(dot[best])>=MIN_DOT
            if len(vectors)<self.limit and (not close or self.mode=='fixed'):
                row = np.rint(127*target).astype('i1')
                additions.append(row)
                value[i] = unit(row.astype(float))
                vectors = np.vstack([vectors,value[i]])
                ids[i] = len(vectors)
            else:
                sign = 1 if dot[best]>=0 else -1
                ids[i] = sign*(best+1)
                value[i] = sign*vectors[best]
                reuse += int(close)
                forced += int(not close)
        rows = np.array(additions,dtype='i1').reshape(-1,WIDTH)
        return Proposal(n,rows,ids,unit(value.ravel()),reuse,forced)

    def commit(self, key: tuple, p: Proposal) -> None:
        """Only a fresh lesson can publish. Old dictionary rows and code pairs stay fixed."""
        if p.version!=len(self.keys) or key in self.keys or len(self.keys)>=LIMIT:
            raise ValueError('Stale proposal, duplicate lesson or registry full')
        if self.signed:
            rows = np.vstack([self.rows,p.rows])
            if p.codes.shape!=(2,) or len(rows)>self.limit or np.abs(p.codes.astype(int)).max()>len(rows):
                raise ValueError('Invalid dictionary proposal')
            self.rows = rows
            self.indices = np.vstack([self.indices,p.codes])
        elif self.mode=='packed':
            self.rows = np.vstack([self.rows,p.rows]) if self.keys else p.rows.copy()
        else:
            self.rows = np.vstack([self.rows[-29:],p.rows])
        self.keys.append(key)
        if self.nbytes>360:
            raise AssertionError('Readout budget exceeded')

    def decoded(self) -> np.ndarray:
        """[registered keys,12] or [last 30,12], ephemeral array only."""
        if not self.keys:
            return np.empty((0,D))
        if self.mode=='packed':
            return np.stack([unpack(q) for q in self.rows])
        rows = self.rows.astype(float)
        rows /= np.maximum(np.linalg.norm(rows,axis=1,keepdims=True),1.e-14)
        if self.signed:
            with_zero = np.vstack([np.zeros(WIDTH),rows])
            out = with_zero[np.abs(self.indices)]*np.sign(self.indices[:,:,None])
            rows = out.reshape(-1,D)
            rows /= np.maximum(np.linalg.norm(rows,axis=1,keepdims=True),1.e-14)
        return rows

    def read(self, keys: list, addresses: dict) -> np.ndarray:
        """Exact key if present, else nearest by frozen language, ties to oldest retained."""
        if not self.keys:
            return np.zeros((len(keys),D))
        rows = self.decoded()
        known = self.keys[-len(rows):]
        lookup = {k:i for i,k in enumerate(known)}
        sim = np.stack([addresses[k] for k in keys]) @ np.stack([addresses[k] for k in known]).T
        idx = [lookup.get(k,j) for k,j in zip(keys,sim.argmax(1),strict=True)]
        return rows[idx]
