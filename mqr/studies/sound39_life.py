"""E39B. Transactional learning with a separate local readout on denied transfers."""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from mqr.studies.cove_student import BASIS, Q
from mqr.studies.sound39_student import Pupil, require

POLICIES = ('plain','solo','one','two','grow')


def linear(student: Pupil, key: tuple | None=None) -> np.ndarray:
    """Six public coefficients including the course's frozen feature mixture."""
    w = student.mean() if key is None else student.recall(key)
    return np.r_[w[:2],2*w[2]*student.maps[student.key if key is None else key]]


def lower(values: np.ndarray) -> float:
    """Heuristic penalization, not a coverage guarantee."""
    return float(values.mean()-values.std(ddof=1)/np.sqrt(len(values)))


def select(hits: np.ndarray, incumbent: int, creating: bool) -> tuple:
    """[1 or 2,8] validation indicators. Return -1 for a local-only commit."""
    require(hits.shape in ((1,8),(2,8)) and np.isin(hits,[0,1]).all()
            and 0<=incumbent<len(hits),'validation')
    hits = hits.astype(float)
    scores = [lower(row-.5) for row in hits]
    gain = None
    if len(hits)==2:
        other = 1-incumbent
        fee = .04 if creating else .015
        gain = lower(hits[other]-hits[incumbent])-fee
        if gain>0. and scores[other]>fee:
            return other,scores,gain
    return (incumbent if scores[incumbent]>0. else -1),scores,gain


class Private:
    """Six readouts per block, without cross-course updates."""
    def __init__(self, direct: bool):
        self.direct = direct
        self.keys = {}
        self.blocks = []

    def add(self,key: tuple,w: np.ndarray) -> None:
        require(key not in self.keys and w.shape==(6,) and np.isfinite(w).all(),'private')
        block,phase = divmod(len(self.keys),6)
        if not phase:
            self.blocks.append(np.zeros((6,6)))
        if self.direct:
            self.blocks[block][phase] = w
        else:
            self.blocks[block] = Q@self.blocks[block]+np.outer(BASIS[0],w)
        self.keys[key] = (block,phase)

    def read(self,key: tuple) -> np.ndarray:
        block,phase = self.keys[key]
        age = min(6,len(self.keys)-6*block)-1-phase
        return self.blocks[block][phase].copy() if self.direct else BASIS[age]@self.blocks[block]


class Registry:
    """One active speaker. All shadow filters receive the same purchased comparisons."""
    def __init__(self, trained: Pupil, policy: str):
        require(policy in POLICIES and trained.arm=='field' and trained.key is None,'initial')
        self.policy = policy
        self.direct = trained.book.groups[0].direct
        self.banks = [trained]
        self.local = Private(self.direct)
        if policy=='two':
            self.banks.append(Pupil('field',self.direct))
        self.active = 0
        self.route = {k:0 for k in trained.maps}
        self.key = None
        self.peak = self.memory()

    def memory(self) -> int:
        total = sum(b.memory() for b in self.banks)+sum(x.nbytes for x in self.local.blocks)
        if self.key is not None:
            total += sum(c.memory() for c in self.shadows)
        self.peak = max(getattr(self,'peak',0),total)
        return total

    def begin(self,key: tuple) -> None:
        require(self.key is None and key not in self.route,'new task')
        self.key = key
        self.shadows = [Pupil('field',self.direct)] if self.policy=='solo' else deepcopy(self.banks)
        if self.policy=='grow' and len(self.banks)==1:
            self.shadows.append(Pupil('field',self.direct))
        for s in self.shadows:
            s.begin(key)
        self.memory()

    def recall(self,key: tuple) -> np.ndarray:
        index = self.route[key]
        return self.local.read(key) if index<0 else linear(self.banks[index],key)

    def choose(self,x: np.ndarray,pts: list,review: tuple | None=None) -> tuple:
        if review is not None:
            return [0,1],int((x[1]-x[0])@self.recall(review)>1.e-12),False,0.
        return self.shadows[self.active].choose(x,pts)

    def mean(self) -> np.ndarray:
        return linear(self.shadows[self.active])

    def update(self,delta: np.ndarray,bit: int) -> list:
        moves = [s.update(delta,bit) for s in self.shadows]
        self.memory()
        return moves[self.active]

    def commit(self, questions: np.ndarray | None, answers=None) -> dict:
        """Freeze predictions before requesting labels. No fitting on monitor points."""
        require(self.key is not None,'no course')
        active = self.active
        vectors = np.stack([linear(s) for s in self.shadows])
        row = dict(active=active,alternatives=vectors.tolist(),fees=0,
                   fits=len(self.shadows)*len(self.shadows[0].cards))
        if self.policy in ('plain','solo'):
            require(questions is None and answers is None,'forbidden extra evidence')
            k = 0 if self.policy=='plain' else -1
        else:
            require(questions.shape==(8,6) and np.isfinite(questions).all(),'questions')
            predictions = (vectors@questions.T>1.e-12).astype(int)
            bits = np.asarray(answers())
            require(bits.shape==(8,) and np.isin(bits,[0,1]).all(),'monitor')
            k,scores,gain = select(predictions==bits,active,len(self.banks)==1)
            row.update(fees=8,predictions=predictions.tolist(),scores=scores,gain=gain)
        if k<0:
            self.local.add(self.key,vectors[active])
            choice = 'separate' if self.policy=='solo' else 'freeze'
        else:
            selected = self.shadows[k]
            selected.seal()
            a,b = selected.book.constraints()
            require(np.min(a@selected.p-b,initial=0.)>=-1.e-8,'unsafe promotion')
            self.memory()
            if k==len(self.banks):
                self.banks.append(selected)
                choice = 'grow'
            else:
                self.banks[k] = selected
                choice = 'reuse' if k==active else 'wake'
            self.active = k
        self.route[self.key] = k
        self.key = None
        del self.shadows
        self.memory()
        return dict(**row,choice=choice,index=k,count=len(self.banks))
