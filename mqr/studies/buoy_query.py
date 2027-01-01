"""E14. Retrieve from raw published text, then learn from a single paid action bit."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from mqr.studies.tide_exclude import probability

DIM = 1024
WIDTH = 5*DIM


def tokenize(text: str) -> tuple:
    return tuple(re.findall(r'[^\W\d_]+', text.casefold()))


def unit(x: np.ndarray) -> np.ndarray:
    return x/np.maximum(1.e-12,np.linalg.norm(x,axis=-1,keepdims=True))


def view(x: np.ndarray) -> np.ndarray:
    """Join equal parts of two causal blocks at every word, [L,2,1024] to [L,1024]."""
    if x.ndim != 3 or x.shape[1:] != (2,DIM) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Missing word-level features')
    return unit(np.concatenate([x[:,0,:DIM//2],x[:,1,DIM//2:]],axis=1).astype(float))


def recent(x: np.ndarray) -> np.ndarray:
    """Four orthogonal block shifts. The oldest block is overwritten before each write."""
    memory = np.zeros((4,x.shape[1]))
    states = []
    for t, row in enumerate(x):
        memory = np.roll(memory,1,axis=0)
        memory[0] = row
        states.append(memory)
    return np.stack(states)


@dataclass(frozen=True)
class Query:
    indices: np.ndarray
    features: np.ndarray
    fallback: bool
    cosine: int


class Library:
    """Archive row IDs are opaque to the learner. No names or parser given."""

    def __init__(self, titles: list[str], states: list[np.ndarray]):
        if len(titles) < 2 or len(set(titles)) != len(titles) or len(states) != len(titles):
            raise ValueError('Ambiguous text collection')
        words = list(map(tokenize,titles))
        fixed = set.intersection(*(set(t) for t in words))
        self.vocab = tuple(sorted(set.union(*(set(t) for t in words))-fixed))
        self.mask = np.array([[v in t for v in self.vocab] for t in words],float)
        if not len(self.vocab) or not self.mask.any(1).all():
            raise ValueError('Uninformative library')
        hidden = [view(x) for x in states]
        if [len(x) for x in hidden] != list(map(len,words)):
            raise ValueError('Mismatched title states')
        self.mean = np.stack([h[-1] for h in hidden])
        self.centers = unit(np.stack([np.mean([h[w.index(v)] for h,w in zip(hidden,words)
                                     if v in w],axis=0) for v in self.vocab]))

    def match(self, text: str, states: np.ndarray) -> Query:
        """Query across every title. Continuous fallback sees no bilingual dictionary."""
        tokens = tokenize(text)
        x = view(states)
        if len(tokens) != len(x):
            raise ValueError('Mismatched query states')
        cosine = int((self.mean @ x[-1]).argmax())
        word = np.array([[s==v for v in self.vocab] for s in tokens],float)
        common = self.mask @ (word.sum(0)>0)
        fallback = not word.any()
        if fallback:
            affinity = x @ self.centers.T
            affinity -= affinity.mean(1,keepdims=True)
            word = np.zeros_like(affinity)
            pos = affinity.argmax(0)
            word[pos,np.arange(len(pos))] = 1.
            common = self.mask @ affinity.max(0)
            ids = np.argsort(-common,kind='stable')[:min(4,len(common))]
        else:
            ids = np.flatnonzero(common==common.max())
        attention = self.mask[ids] @ word.T
        attention -= attention.mean(0)
        idx = np.flatnonzero(np.any(attention!=0,axis=0))
        if not len(idx):
            return Query(ids,np.zeros((len(ids),WIDTH)),fallback,cosine)
        q = recent(x)[idx]
        # Every position has the same transform. No hand-selected verb or modifier.
        prod = unit(q[:,1]*np.roll(q[:,2],137,axis=1))
        groups = [attention[:,idx] @ block for block in [*q.transpose(1,0,2),prod]]
        scales = [max(np.linalg.norm(g),1.e-9) for g in groups]
        features = np.hstack([g/s for g,s in zip(groups,scales)])*np.sqrt(len(ids)/5)
        return Query(ids,features,fallback,cosine)


def direction(g: np.ndarray, cache: list, protected: list) -> np.ndarray:
    """Constrained natural step in I + 4 U^T U metric, without a dense D x D matrix."""
    rhs = np.stack([g,*protected])
    if cache:
        u = np.stack(cache)
        rhs -= np.linalg.solve(u @ u.T + .25*np.eye(len(u)),u @ rhs.T).T @ u
    if not protected:
        return rhs[0]
    a = np.stack(protected)
    gram = a @ rhs[1:].T
    out = rhs[0] - np.linalg.solve(gram,a @ rhs[0]) @ rhs[1:]
    if np.max(np.abs(a @ out)) > 1.e-9:
        raise ArithmeticError('Projection failed')
    return out


def choose_row(actions: np.ndarray, start: int, random: bool = False) -> int:
    """Choose on committed candidate actions only. No teacher response available yet."""
    if (actions.ndim!=2 or actions.shape[1]!=32 or not len(actions)
            or not np.all(np.abs(actions)==1) or not isinstance(start,(int,np.integer))
            or not 0<=start<32):
        raise ValueError('Bad action panel')
    balance = np.abs(actions.sum(0))
    return start if random else int((np.roll(balance,-start).argmin()+start)%32)


class Reader:
    """One-step causal interface, raw 32 actions before a single Boolean verdict."""

    def __init__(self, mode: str = 'full'):
        if mode not in ('full','isotropic','free','both_off','random','linear'):
            raise ValueError('Unknown reader')
        self.mode = mode
        self.w = np.zeros(WIDTH)
        self.pending = None
        self.clock = 0
        self.memory, self.anchors, self.values = [],[],[]
        self.block = -1

    def offer(self, query: Query, actions: np.ndarray, start: int) -> tuple:
        if self.pending is not None:
            raise RuntimeError('Unpaid decision')
        x = query.features
        if (x.shape!=(len(actions),WIDTH) or not np.isfinite(x).all()
                or query.indices.shape!=(len(actions),)):
            raise ValueError('Inconsistent features')
        if self.mode=='linear':
            x = x.copy()
            x[:,-DIM:] = 0.
        k = choose_row(actions,start,self.mode=='random')
        scores = x @ self.w
        pick = int(scores.argmax())
        self.pending = x.copy(),scores,actions[:,k].copy(),pick
        return int(query.indices[pick]),actions[pick].copy(),k

    def settle(self, correct: bool) -> dict:
        if self.pending is None or type(correct) is not bool:
            raise ValueError('One committed Boolean verdict needed')
        x, scores, seen, pick = self.pending
        ok = seen==(seen[pick] if correct else -seen[pick])
        g = (probability(scores+np.log(19.)*ok)-probability(scores)) @ x
        ng = float(np.linalg.norm(g))
        step = np.zeros_like(g)
        if ng>1.e-10:
            d = direction(g,self.memory,self.anchors)
            length = np.linalg.norm(d)
            if length>1.e-10:
                step = d*(min(2.*ng,1.)/length)
            if self.mode not in ('isotropic','both_off'):
                self.memory = (self.memory+[g/ng])[-16:]
        self.w += step
        drift = 0.
        if self.anchors:
            drift = float(np.abs(np.stack(self.anchors) @ self.w-self.values).max())
            if drift>1.e-8:
                raise ArithmeticError('Lost paid reference')
        if (self.mode not in ('free','both_off') and self.block!=self.clock//8
                and correct and ok.sum()==1 and len(x)>1):
            scores[pick] = -np.inf
            a = x[pick]-x[scores.argmax()]
            if np.linalg.norm(direction(a,[],self.anchors))>.001:
                self.block = self.clock//8
                self.anchors.append(a)
                self.values.append(float(a @ self.w))
        self.clock += 1
        self.pending = None
        return dict(compatible=int(ok.sum()),information=bool(ok.any() and not ok.all()),
                    step=float(np.linalg.norm(step)),gradient=ng,drift=drift,anchors=len(self.anchors))

