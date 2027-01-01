"""E44B. Learn a joint distribution over the meanings of up to three personal names."""
from __future__ import annotations

from itertools import product

import numpy as np

from mqr.studies.cove_student import BASIS, Q
from mqr.studies.crossing42_compact import Compact
from mqr.studies.quay44_student import Question, actor, require
from mqr.studies.tide43_adjoint import evidence
from mqr.studies.tide43_short import Short

MAPS = np.array(list(product(range(3),repeat=3)),dtype=np.int64)
FREE = np.full(len(MAPS),1./len(MAPS))
BIJECTION = np.array([len(set(row)) == 3 for row in MAPS],float)/6
RELATED = .5*(BIJECTION+FREE)


def evolve(current: np.ndarray, total: np.ndarray, n: int, base: np.ndarray) -> np.ndarray:
    """At each boundary allow either persistence, a fresh mapping, or a past mapping."""
    if not n:
        return base.copy()
    return .80*current+.15*base+.05*total/n


def likelihood(cards: list[np.ndarray]) -> np.ndarray:
    """Relative predictive likelihood for the initial meaning, marginalizing hidden sign."""
    both = evidence(cards)
    raw = both[:3]+both[3:]
    return raw/raw.sum()


class Lexical(Question, Short, Compact):
    """Two orthogonal coordinates per sealed lesson beyond the old protected readout.

    The direct control retains two 27-vectors instead, independent of stream length.
    Public names are assigned positions in order of appearance, never by spelling.
    """

    def __init__(self, related: bool, direct: bool = False):
        super().__init__('solo',direct=direct)
        self.question = 'target'
        self.base = RELATED if related else FREE
        self.keys: dict[str,int] = {}
        self.messages: list[np.ndarray] = []
        if direct:
            self.current = self.base.copy()
            self.total = np.zeros_like(self.base)

    def message(self, index: int) -> np.ndarray:
        """Recover the normalized [3] likelihood from one packed [6,2] block."""
        if self.direct or not 0 <= index < len(self.aliases):
            raise IndexError(index)
        b,j = divmod(index,6)
        age = min(len(self.aliases)-6*b,6)-1-j
        xy = BASIS[age]@self.messages[b]
        row = np.r_[xy,1.-xy.sum()]
        require(row.min()>0. and np.isfinite(row).all(), 'damaged evidence')
        return row

    def next_map(self) -> np.ndarray:
        """Reconstruct the predictive filter from the frozen likelihoods on demand."""
        if self.direct:
            return evolve(self.current,self.total,len(self.aliases),self.base)
        state = self.base.copy()
        total = np.zeros_like(state)
        for j,name in enumerate(self.aliases):
            prior = evolve(state,total,j,self.base)
            state = prior*self.message(j)[MAPS[:,self.keys[name]]]
            state /= state.sum()
            total += state
        return evolve(state,total,len(self.aliases),self.base)

    def begin(self, alias: str) -> None:
        require(self.active is None and isinstance(alias,str) and alias, 'invalid lesson')
        require(alias in self.keys or len(self.keys)<3, 'this study allows three distinct names')
        key = self.keys.setdefault(alias,len(self.keys))
        start = np.bincount(MAPS[:,key],weights=self.next_map(),minlength=3)
        self.active = alias
        self.count = 0
        self.cards = []
        self.post = .5*np.tile(start,2)
        self.memory()
        self.verify()

    def seal(self) -> None:
        require(self.active is not None and self.cards, 'unfinished lesson')
        msg = likelihood(self.cards)
        if self.direct:
            posterior = self.next_map()*msg[MAPS[:,self.keys[self.active]]]
            self.current = posterior/posterior.sum()
            self.total += self.current
        else:
            if len(self.aliases)%6 == 0:
                self.messages.append(np.zeros((6,2)))
            self.messages[-1] = Q@self.messages[-1]+np.outer(BASIS[0],msg[:2])
        super().seal()
        if not self.direct:
            np.testing.assert_allclose(self.message(len(self.aliases)-1),msg,atol=1.e-12,rtol=0.)

    def memory(self) -> int:
        amount = super().memory()
        if self.direct:
            amount += self.current.nbytes+self.total.nbytes
        else:
            amount += sum(v.nbytes for v in self.messages)
        self.peak = max(self.peak,amount)
        return amount


def learner(name: str, direct: bool = False) -> Compact:
    """Four competitors use the same second question, budget and read-only retrieval."""
    if name in ('linked','free'):
        return Lexical(name == 'linked', direct)
    require(name in ('target','solo'), 'unknown learner')
    return actor(name,direct)
