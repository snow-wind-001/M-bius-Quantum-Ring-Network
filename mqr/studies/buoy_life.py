"""E14. Frozen incumbents, optional early reuse and train-then-monitor readout admission."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mqr.studies.buoy_query import DIM, WIDTH, Query, Reader, tokenize

POLICIES = ('grow','rapid','four','eight','shared')
PATHS = ('write','direct','local','late','product')


def address(text: str, vocabulary: tuple) -> tuple:
    """Exact visible bag of words after suppressing all variable archive terms."""
    return tuple(sorted(w for w in tokenize(text) if w not in vocabulary))


def paths(q: Query, text: str, states: np.ndarray, titles: list[set]) -> dict:
    """Attach word responses to different document candidates, independent of action labels."""
    tokens = tokenize(text)
    if states.shape!=(len(tokens),5,DIM) or q.fallback:
        raise ValueError('Need lexical support and five causal states per word')
    match = np.asarray([[w in titles[int(j)] for w in tokens] for j in q.indices],float)
    match -= match.mean(0)
    result = {'product':q.features[:,-DIM:], 'direct':np.zeros((len(q.indices),DIM))}
    for i,name in enumerate(('write','local','late'),2):
        y = match @ states[:,i].astype(float)
        result[name] = np.sqrt(len(y)/5)*y/max(1.e-9,np.linalg.norm(y))
    return result


def select(q: Query, heads: dict, path: str) -> Query:
    return Query(q.indices,np.column_stack((q.features[:,:-DIM],heads[path])),q.fallback,q.cosine)


@dataclass
class Pending:
    base: int
    reader: Reader = field(default_factory=lambda:Reader('both_off'))
    prior_hits: list = field(default_factory=list)
    monitor: list = field(default_factory=list)


class Pool:
    """The routing key is observable. No course order, answer key or phase identifier."""

    def __init__(self, policy: str):
        if policy not in POLICIES:
            raise ValueError('Unknown policy')
        self.policy = policy
        self.vectors = [np.zeros(WIDTH)]
        self.links: dict[tuple,int] = {}
        self.pending: dict[tuple,Pending] = {}
        self.shared = Reader('both_off') if policy=='shared' else None
        self.last = 0
        self.unpaid = None
        self.paid = 0
        self.peak = self.resident()
        self.products = 0

    def resident(self) -> int:
        return (len(self.vectors)+len(self.pending)+int(self.shared is not None))*WIDTH*8

    def weights(self, key: tuple) -> np.ndarray:
        if self.shared:
            return self.shared.w
        if key in self.links:
            return self.vectors[self.links[key]]
        if self.policy in ('four','eight'):
            return self.pending[key].reader.w if key in self.pending else self.vectors[0]
        j = self.pending[key].base if key in self.pending else self.last
        return self.vectors[j]

    def offer(self, key: tuple, query: Query, acts: np.ndarray, ticket: int) -> tuple:
        if self.unpaid is not None:
            raise RuntimeError('Pay before proceeding')
        if (type(ticket) is not int or not len(acts) or not 0<=ticket<32 or acts.shape!=(len(query.indices),32)
                or not np.all(np.abs(acts)==1) or query.features.shape!=(len(acts),WIDTH)
                or not np.isfinite(query.features).all() or not key):
            raise ValueError('Invalid request')
        balance = np.abs(acts.sum(0))
        if balance[ticket] != balance.min():
            raise ValueError('Non-maximal ticket')
        x = query.features
        pick = int((x @ self.weights(key)).argmax())
        self.products += len(acts)
        act = acts[pick].copy()
        if key in self.links:
            self.last = self.links[key]
            return pick,act,None
        if self.shared:
            self.shared.offer(query,acts,ticket)
            self.unpaid = key,act[ticket],None,None
            return pick,act,ticket
        if key not in self.pending:
            self.pending[key] = Pending(self.last)
            self.peak = max(self.peak,self.resident())
        p = self.pending[key]
        rival = None
        if self.policy in ('grow','rapid'):
            # Include the original frozen zero vector as a legitimate no-op.
            rival = [int(acts[(x @ w).argmax(),ticket]) for w in self.vectors]
            self.products += len(acts)*len(rival)
        shadow = int(acts[(x @ p.reader.w).argmax(),ticket])
        self.products += len(acts)
        if not p.monitor and (p.reader.clock<4 or self.policy=='eight'):
            _,_,chosen = p.reader.offer(query,acts,ticket)
            if ticket!=chosen:
                raise ValueError('Non-maximal ticket')
        self.unpaid = key,act[ticket],rival,(shadow,bool(np.any(acts[:,ticket]!=act[ticket])))
        return pick,act,ticket

    def _activate(self, key: tuple, winner: int) -> str:
        p = self.pending.pop(key)
        if winner<0:
            self.vectors.append(p.reader.w.copy())
            winner = len(self.vectors)-1
            mode = 'expand'
        else:
            mode = 'freeze' if winner==0 else 'reuse'
        self.last = winner
        self.links[key] = winner
        return mode

    def settle(self, verdict: bool) -> tuple:
        """Settle only the selected row. Monitoring never changes a candidate's parameters."""
        if self.unpaid is None or type(verdict) is not bool:
            raise ValueError('One paid Boolean needed')
        key,a,rival,extra = self.unpaid
        y = int(a if verdict else -a)
        self.paid += 1
        self.unpaid = None
        if self.shared:
            return 'shared',self.shared.settle(verdict)['step']
        p = self.pending[key]
        shadow,info = extra
        if p.reader.pending is not None:
            step = p.reader.settle(bool(y==shadow))['step']
            if self.policy in ('four','eight'):
                if p.reader.clock==(4 if self.policy=='four' else 8):
                    return self._activate(key,-1),step
            else:
                p.prior_hits.append(([int(v==y) for v in rival],info))
                if (self.policy=='rapid' and len(p.prior_hits)==4 and sum(r[1] for r in p.prior_hits)>=3):
                    wins = [i for i in range(1,len(rival)) if all(i<len(r) and r[i] for r,_ in p.prior_hits)]
                    if wins:
                        return self._activate(key,wins[0]),step
            return 'teach',step
        p.monitor.append(([int(v==y) for v in rival],int(shadow==y)))
        if len(p.monitor)<4:
            return 'monitor',0.
        # Late arrivals cannot compete without four observations.
        old = np.sum([row[:len(p.monitor[0][0])] for row,_ in p.monitor],axis=0)
        new = sum(b for _,b in p.monitor)
        if max(new,old.max())<3:
            del self.pending[key]
            self.last = p.base
            return 'reject',0.
        winner = -1 if new>old.max() else int(old.argmax())
        return self._activate(key,winner),0.

