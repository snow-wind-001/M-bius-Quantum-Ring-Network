"""Bounded dictionary for adapting previously unseen ordered pairs of user-defined verbs."""
from __future__ import annotations

import numpy as np


class Lexicon:
    """Unpublished pairs use a minimum-change fit. Registered meanings remain frozen."""
    def __init__(self, mode: str, queries: np.ndarray, direction: np.ndarray, order: tuple):
        if mode not in ('semantic','joint','words','first','fixed','lookup'):
            raise ValueError(mode)
        self.mode = mode
        self.index = {p:i for i,p in enumerate(order)}
        words = np.eye(8)
        x = np.stack([words[a]-words[b] for a,b in order])/np.sqrt(2.)
        # Qwen features, or the same features augmented with exact role differences.
        self.x = {'words':x,'joint':np.column_stack((queries,x))/np.sqrt(2.)}.get(mode,queries)
        self.prior = np.zeros(len(x)) if mode in ('first','words','lookup') else .1*np.tanh(queries@direction)
        self.w = np.zeros(self.x.shape[1])
        self.frozen = {}
        self.known = {}

    def choose(self, pair: tuple) -> int:
        if pair in self.frozen:
            return self.frozen[pair]
        if self.mode=='lookup':
            a,b = pair
            return self.known.get(a,1-self.known.get(b,1))
        i = self.index[pair]
        return int(self.prior[i]+self.x[i]@self.w<0)

    def publish(self, pair: tuple, side: int) -> float:
        """Project onto an additional equality in the orthogonal complement of old rows."""
        if side not in (0,1) or pair in self.frozen:
            raise ValueError('Unsupported correction')
        old = tuple(self.frozen)
        step = 0.
        if self.mode in ('words','joint','semantic'):
            i = self.index[pair]
            v = self.x[i]
            u = v.copy()
            if old:
                a = self.x[[self.index[p] for p in old]]
                u -= a.T@np.linalg.lstsq(a@a.T,a@v,rcond=1.e-12)[0]
            if v@u>1.e-10:
                delta = (1-2*side-self.prior[i]-v@self.w)*u/(v@u)
                if old and np.max(np.abs(a@delta))>1.e-8:
                    raise ArithmeticError('Old score drift')
                self.w += delta
                step = float(np.linalg.norm(delta))
        if self.mode=='lookup':
            a,b = pair
            if a in self.known or b in self.known:
                raise ValueError('Only disjoint training pairs are allowed')
            self.known[a],self.known[b] = side,1-side
        self.frozen[pair] = side
        return step
