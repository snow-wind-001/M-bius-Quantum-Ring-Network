"""A protected, expandable three-way interpreter. No teacher inputs in choose()."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_engine import L, R, require
from mqr.studies.cove_student import Q, BASIS
from mqr.studies.sound39_student import maps_for
from mqr.studies.estuary38_student import AVERAGE, DIAG

ARMS = ('bank', 'solo', 'five')
UNIFORM = np.full(3, 1./3)
OPS = np.stack((np.eye(100), AVERAGE, DIAG))


def menu(ring, axis: int, explicit: int, pts: list) -> np.ndarray:
    """[16,3] public estimates for three possible interpretations of one unknown slot."""
    require(axis in (0,1) and explicit in (0,1,2) and len(set(pts)) == len(pts) == 16, 'query')
    boards = np.stack([maps_for(ring.read(t)[0]).mean(1) for t in range(3)])
    boards[1:] = boards[:1]-boards[1:]
    if axis == 0:
        return OPS[explicit, pts] @ boards.T
    return (OPS[:, pts] @ boards[explicit]).T


def likelihood(d: np.ndarray) -> np.ndarray:
    return .5+.46*np.tanh(3.*d)


def information(d: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Mutual information in nats for [candidates,3] possible utility differences."""
    q = likelihood(d)
    def entropy(v):
        return -v*np.log(v)-(1.-v)*np.log(1.-v)
    return np.maximum(0., entropy(q@p)-entropy(q)@p)


class Lexicon:
    """One categorical posterior per key, one signed constraint per course, six writes per ring."""

    def __init__(self, policy: str = 'bank', direct: bool = False):
        require(policy in (*ARMS, 'free'), 'invalid policy')
        self.policy = policy
        self.direct = direct
        self.shared = {}
        self.blocks = []
        self.aliases = []
        self.active = None
        self.peak = 0

    def read(self, idx: int) -> np.ndarray:
        if not 0 <= idx < len(self.aliases):
            raise IndexError(idx)
        b, j = divmod(idx, 6)
        if self.direct:
            return self.blocks[b][j].copy()
        return BASIS[min(6, len(self.aliases)-6*b)-1-j] @ self.blocks[b]

    def recall(self, idx: int) -> np.ndarray:
        sealed = self.read(idx)[:3]
        if self.policy == 'solo':
            return sealed
        return .5*(sealed+self.shared[self.aliases[idx]])

    def begin(self, alias: str) -> None:
        require(self.active is None and isinstance(alias, str) and alias, 'missing alias or unsealed')
        self.active = alias
        if self.policy == 'solo' or alias not in self.shared:
            self.shared[alias] = UNIFORM.copy()
        self.cards = []
        self.count = 0
        self.constraints = [self.read(i)[3:] for i, key in enumerate(self.aliases)
                            if key == alias and self.policy not in ('solo','free')]
        self.memory()

    @property
    def p(self) -> np.ndarray:
        return self.shared[self.active]

    def choose(self, x: np.ndarray, pts: list, review: int | None = None) -> tuple:
        require(x.shape == (16, 3) and np.isfinite(x).all(), 'menu')
        if review is None:
            require(self.active is not None and self.count < 16, 'closed')
            p = self.p
            scores = information(x[R]-x[L], p)
            j = int(np.argmax(scores.round(10)))
            gain = float(scores[j])
            buy = self.count < 5 if self.policy == 'five' else (
                self.count == 0 or (gain >= .035 and len(self.cards) < 8))
            self.count += 1
            if not buy:
                j = 0
        else:
            p, gain, j, buy = self.recall(review), 0., 0, False
        a,b = int(L[j]), int(R[j])
        gap = float((x[b]-x[a])@p)
        bit = int(gap > 1.e-12 or (abs(gap) <= 1.e-12 and pts[b] < pts[a]))
        return [a,b],bit,buy,gain

    def update(self, delta: np.ndarray, answer: int) -> list:
        require(self.active is not None and delta.shape == (3,) and np.isfinite(delta).all()
                and type(answer) is int and answer in (0,1), 'receipt')
        z = (2*answer-1)*delta
        r = self.p * likelihood(z)
        direction = (.997*r/r.sum() + .003*UNIFORM) - self.p
        alpha = 1.
        for row in self.constraints:
            slack = row[:3]@self.p - row[3]
            require(slack >= -1.e-9, 'old constraint broken')
            change = row[:3]@direction
            if change < 0. and slack+change < -1.e-12:
                alpha = min(alpha, max(0., slack)/(-change))
        self.shared[self.active] = self.p+alpha*direction
        self.cards.append(z)
        require(abs(self.p.sum()-1.) < 1.e-9 and self.p.min() >= 0., 'simplex')
        self.memory()
        return [float(np.linalg.norm(alpha*direction)), float(alpha), int(alpha<1.)]

    def seal(self) -> None:
        require(self.active is not None and len(self.cards)>0, 'empty lesson')
        good = [z for z in self.cards if z@self.p > 2.e-9]
        z = min(good, key=lambda a: round(float(a@self.p), 10)) if good else np.zeros(3)
        item = np.r_[self.p,z,.5*z@self.p]
        slot = len(self.aliases)%6
        if not slot:
            self.blocks.append(np.zeros((6, 7)))
        if self.direct:
            self.blocks[-1][slot] = item
        else:
            self.blocks[-1] = Q@self.blocks[-1]+np.outer(BASIS[0],item)
        self.aliases.append(self.active)
        self.memory()
        self.active = None
        del self.cards, self.constraints

    def memory(self) -> int:
        arrays = [*self.shared.values(), *self.blocks]
        if self.active is not None:
            arrays.extend([*self.cards,*self.constraints])
        amount = sum(a.nbytes for a in arrays)
        self.peak = max(self.peak, amount)
        return amount
