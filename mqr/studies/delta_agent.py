"""E20. Online evidence for reusing a function, with two explicit novelty models."""
from __future__ import annotations

from math import factorial

import numpy as np

from mqr.studies.shore_agent import GAIN, SIZE, Skill, Student

RULES = ('iid', 'e19', 'novel', 'soft', 'guard')
THRESHOLD = 20.
PERM_SCALE = SIZE**SIZE / factorial(SIZE)


def _layers(n: int) -> tuple:
    """Indices for appending an unused address to a partial assignment."""
    result = []
    subsets = [[s for s in range(1 << n) if s.bit_count()==k] for k in range(n+1)]
    for k in range(n):
        end = {s:i for i,s in enumerate(subsets[k+1])}
        arcs = [(i,j,end[s | (1<<j)]) for i,s in enumerate(subsets[k])
                for j in range(n) if not s & (1<<j)]
        i,j,t = np.array(arcs).T
        result.append((i,j,t))
    return tuple(result)


LAYERS = _layers(SIZE)


def permutation(row: np.ndarray) -> tuple[float,np.ndarray]:
    """For stochastic [8,8] row probabilities return distinct mass and conditional marginals."""
    if row.shape!=(SIZE,SIZE) or not np.isfinite(row).all() or row.min()<0:
        raise ValueError('Invalid row evidence')
    left = [np.ones(1)]
    for k,(i,j,t) in enumerate(LAYERS):
        left.append(np.bincount(t,left[-1][i]*row[k,j]))
    mass = float(left[-1][0])
    if mass<1.e-200:
        # A vanishing permutation contributes no mass at float precision relative to iid.
        return 0.,row.copy()
    right = np.ones(1)
    post = np.empty_like(row,dtype=float)
    for k in reversed(range(SIZE)):
        i,j,t = LAYERS[k]
        paths = right[t]*row[k,j]
        post[k] = np.bincount(j,left[k][i]*paths)
        right = np.bincount(i,paths)
    return mass,post/mass


class Evidence(Skill):
    """Alternative dictionaries fixed at first observation, including their fallback noise."""
    rule = 'guard'

    def odds(self, lift: np.ndarray) -> np.ndarray:
        """Marginal likelihood of each old proposal, relative to independent new rows."""
        return lift.prod(1)/len(self.maps)

    def estimate(self) -> tuple[np.ndarray,np.ndarray,float,float]:
        z = np.exp(GAIN*(self.wins-self.wins.max(1,keepdims=True)))
        rows = z/z.sum(1,keepdims=True)
        if self.rule=='iid':
            return rows,np.ones(1),0.,0.
        if self.rule=='e19':
            m,w = super().posterior()
            return m,w,0.,0.
        mass,perm = permutation(rows)
        b = PERM_SCALE*mass
        fallback = (rows+b*perm)/(1.+b)
        n = len(self.maps)
        if not n:
            return fallback,np.ones(1),0.,b
        idx = np.arange(SIZE)
        f = rows[idx,self.maps]
        lift = .08+.92*SIZE*f
        odds = self.odds(lift)
        ratio = float(odds.sum()/max(1.,b))
        if self.rule=='guard' and ratio<THRESHOLD:
            return fallback,np.append(np.zeros(n),1.),ratio,b
        weights = np.append(odds,.5*(1.+b))
        weights /= weights.sum()
        coeff = weights[:-1,None]/lift
        m = weights[-1]*fallback + .08*rows*coeff.sum(0)[:,None]
        np.add.at(m,(idx,self.maps),.92*SIZE*coeff*f)
        return m,weights,ratio,b

    def posterior(self) -> tuple[np.ndarray,np.ndarray]:
        m,w,_,_ = self.estimate()
        return m,w


def new_task(archive: list, depth: int, rule: str) -> Evidence:
    """No future task type, true mapping or announced stage is an input."""
    if rule not in RULES:
        raise ValueError('Unknown reuse policy')
    record = Evidence.begin(archive,0 if rule in ('iid','novel') else depth)
    record.rule = rule
    return record


class Learner(Student):
    def __init__(self, rule: str = 'guard', *, fifo: bool = False):
        if rule not in RULES:
            raise ValueError(rule)
        super().__init__('queue' if fifo else 'compose')
        self.rule = rule
        self.max_ratio = {}
        self.admitted = {}

    def new_skill(self, archive: list, depth: int) -> Skill:
        return new_task(archive,depth,self.rule)

    def settle(self, correct: bool | None, *, skip: bool = False) -> None:
        super().settle(correct,skip=skip)
        if correct is not None and self.rule in ('guard','soft'):
            name = self.active
            record = self.book[name]
            _,_,ratio,_ = record.estimate()
            self.max_ratio[name] = max(self.max_ratio.get(name,0.),ratio)
            if ratio>=THRESHOLD:
                self.admitted.setdefault(name,int(record.receipts.sum()))
