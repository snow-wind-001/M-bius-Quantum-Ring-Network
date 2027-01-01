"""E14 supplementary role inference for the restricted one-omitted-item family."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.buoy_query import tokenize, recent, view, unit
from mqr.studies.buoy_life import address
from mqr.studies.tide_exclude import probability

MODES = ('cold','lexical','warm','no_loop','neural','random')


@dataclass(frozen=True)
class Roles:
    key: tuple
    names: tuple
    row: np.ndarray
    vectors: np.ndarray


def analyze(text: str, states: np.ndarray, vocabulary: tuple, titles: list[set], ids: np.ndarray) -> Roles:
    """Generic local context keys, one per distinct variable word. No command parsing."""
    tokens = tokenize(text)
    pos = [i for i,w in enumerate(tokens) if w in vocabulary]
    terms = [tokens[i] for i in pos]
    if (len(pos)!=4 or len(set(terms))!=4 or states.shape!=(len(tokens),5,1024)
            or not np.isfinite(states).all() or ids.ndim!=1 or ids.dtype.kind not in 'iu'
            or not len(ids) or ids.min()<0 or ids.max()>=len(titles)):
        raise ValueError('Expected four distinct variable words and their contexts')
    masked = ['*' if w in vocabulary else w for w in tokens]
    keys = [tuple(masked[max(0,i-3):i]) for i in pos]
    if len(set(keys))!=4:
        raise ValueError('Repeated contexts')
    order = sorted(range(4),key=keys.__getitem__)
    names = tuple(keys[i] for i in order)
    omitted = []
    for j in ids:
        missing = [rank for rank,i in enumerate(order) if terms[i] not in titles[j]]
        if len(missing)!=1 or missing[0] in omitted:
            raise ValueError('Need distinct three-item supports')
        omitted.append(missing[0])
    points = np.array([pos[i] for i in order])
    local = recent(view(states[:,:2]))[points]
    x = np.column_stack((local.reshape(4,-1),states[points,2]))
    return Roles(address(text,vocabulary),names,np.array(omitted),x-x.mean(0))


@dataclass
class Evidence:
    names: tuple
    prior: np.ndarray
    votes: np.ndarray
    accum: np.ndarray
    count: int = 0
    choice: int | None = None


class RoleReader:
    """Learn from one bit at a time. Guard committed contexts by keeping them immutable."""

    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError('Unknown mode')
        self.mode = mode
        self.slots: dict[tuple,Evidence] = {}
        self.signs: dict[tuple,int] = {}
        self.prototypes: list[np.ndarray] = []
        self.pending = None
        self.paid = 0

    def vectors(self, item: Roles) -> np.ndarray:
        return unit(item.vectors[:,:4096] if self.mode=='no_loop' else item.vectors)

    def begin(self, item: Roles) -> Evidence:
        """Create local priors without observing any answer. Calling this alone has no effect."""
        x = self.vectors(item)
        prior = np.zeros(4)
        if self.mode in ('lexical','warm','no_loop'):
            prior += 2*np.array([self.signs.get(k,0) for k in item.names])
        if self.mode in ('warm','no_loop','neural') and self.prototypes:
            prior += 2*(x @ unit(np.mean(self.prototypes,axis=0)))
        return Evidence(item.names,prior,np.zeros(4),np.zeros_like(x))

    def scores(self, item: Roles) -> np.ndarray:
        s = self.slots.get(item.key)
        if s is None:
            s = self.begin(item)
        if s.names!=item.names:
            raise ValueError('Ambiguous context')
        if s.choice is not None:
            return np.eye(4)[s.choice]
        return s.votes+s.prior

    def offer(self, item: Roles, actions: np.ndarray, permutation: np.ndarray) -> tuple:
        if self.pending is not None:
            raise RuntimeError('Unpaid prediction')
        if (actions.shape!=(len(item.row),32) or not len(actions)
                or permutation.shape!=(32,) or permutation.dtype.kind not in 'iu'
                or not np.all(np.abs(actions)==1) or not np.array_equal(np.sort(permutation),np.arange(32))):
            raise ValueError('Bad actions or row order')
        z = self.scores(item)
        if item.key not in self.slots:
            self.slots[item.key] = self.begin(item)
        s = self.slots[item.key]
        pick = int(z[item.row].argmax())
        top = int(item.row[pick])
        if s.choice is not None:
            if top!=s.choice:
                return pick,None,'unavailable'
            return pick,None,'wake'
        valid = (actions!=actions[pick]).any(0)
        if not valid.any():
            return pick,None,'same'
        other = np.arange(4)!=top
        monitor = s.count>=2 and s.votes[top]>0 and z[top]>=3+z[other].max()
        weights = probability(z[item.row])
        loss = (weights @ (actions!=actions[pick]) if monitor else -np.abs(weights @ actions))
        if self.mode=='random':
            loss = np.zeros(32)
        row = int(permutation[np.where(valid[permutation],loss[permutation],-np.inf).argmax()])
        self.pending = (item,top,monitor,actions[:,row]==actions[pick,row])
        return pick,row,'monitor' if monitor else 'teach'

    def settle(self, correct: bool) -> str:
        if self.pending is None or type(correct) is not bool:
            raise ValueError('Expected one purchased bit')
        item,top,monitor,aligned = self.pending
        s = self.slots[item.key]
        self.pending = None
        self.paid += 1
        s.count += 1
        s.accum += self.vectors(item)
        if monitor and correct:
            s.choice = top
            for i,k in enumerate(item.names):
                self.signs[k] = 1 if i==top else -1
            self.prototypes.append(unit(s.accum[top]))
            return 'publish'
        s.votes[item.row] += np.where(aligned==correct,1.,-1.)
        return 'failed' if monitor else 'update'

