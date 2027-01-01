"""Cross-criterion acquisition using a bank of frozen readouts and a low-rank prior."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_engine import initial, require
from mqr.studies.loom_engine import BASE, D, Learner

TASKS = ('P','O','N')
GAIN = 16.
MODES = ('bridge','cold','carry','permuted','copy')


def center(task: int) -> np.ndarray:
    """Return public prior [417]. The two ownership tasks use identical color influence."""
    require(task in (0,1,2),'unknown criterion')
    if task == 0:
        return np.r_[initial(),np.zeros(D-129)]
    w = np.zeros(D)
    w[34],w[49] = 1.,-1.
    return w


def directions(bank: list, scrambled: int | None = None) -> np.ndarray:
    """[417,k] readouts normalized in the H0 metric. Random controls preserve the Gram matrix."""
    if not bank:
        return np.empty((D,0))
    root = np.sqrt(BASE)[:,None]
    white = root*np.stack(bank,axis=1)
    white /= np.maximum(1.e-12,np.linalg.norm(white,axis=0))
    if scrambled is not None:
        rng = np.random.default_rng(scrambled)
        white = white[rng.permutation(D)]*rng.choice([-1.,1.],(D,1))
    return white/root


def information(u: np.ndarray) -> np.ndarray:
    """Invert diag(1/BASE) + GAIN U U' with a k by k Woodbury solve."""
    d = np.diag(BASE)
    if not u.shape[1]:
        return d
    rays = BASE[:,None]*u
    small = np.eye(u.shape[1])/GAIN+u.T@rays
    return d-rays@np.linalg.solve(small,rays.T)


class Student:
    """Per-task frozen vectors, or one continuously updated ranker with exact anchor scores."""

    def __init__(self, mode: str, seed: int, task: int):
        require(mode in MODES,'mode')
        self.mode,self.seed,self.task = mode,seed,task
        self.bank = {}
        self.model = Learner()
        self.model.w = center(task)
        self.model.rhs = BASE*self.model.w
        self.peak = self.size()

    def size(self) -> int:
        return self.model.size()+sum(w.nbytes for w in self.bank.values())

    def switch(self, task: int, last: bool) -> None:
        require(task != self.task and task not in self.bank,'repeated training task')
        if self.mode=='carry':
            self.model.protect(last)
        else:
            self.bank[self.task] = self.model.w.copy()
            model = Learner()
            model.changed = True
            model.w = self.bank[self.task].copy() if self.mode=='copy' else center(task)
            if self.mode in ('bridge','permuted'):
                shift = self.seed+772000 if self.mode=='permuted' else None
                model.precision = information(directions(list(self.bank.values()),shift))
            model.rhs = model.precision @ model.w
            self.model = model
        self.task = task
        self.peak = max(self.peak,self.size())

    def read(self, task: int) -> np.ndarray:
        if task == self.task or self.mode=='carry':
            return self.model.w
        return self.bank[task]

    def choose(self, task: int, x: np.ndarray, points: list) -> tuple:
        margin = float((x[1]-x[0]) @ self.read(task))
        return int(margin > 0. or (margin == 0. and points[1]<points[0])),margin

    def learn(self, task: int, x: np.ndarray, ranks: list) -> float:
        require(self.task==task,'cannot teach old guard')
        result = self.model.learn(x,ranks)
        self.peak = max(self.peak,self.size())
        return result
