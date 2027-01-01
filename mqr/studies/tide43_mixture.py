"""E43B. Online mixture of recent, earlier and uninformative interpretations."""
from __future__ import annotations

import numpy as np

from mqr.studies.crossing42_compact import Compact
from mqr.studies.crossing42_student import probability, require
from mqr.studies.strait41_alias import UNIFORM

SHARE = .15
MODES = ('bank','fixed','no_old')


class Recall(Compact):
    """Three [6] shadow distributions share the paid stream and the same sealed history."""

    def __init__(self, mode: str='bank', direct: bool=False):
        require(mode in MODES,'unknown mode')
        super().__init__('bank',direct=direct)
        self.mode = mode
        self.credit = UNIFORM.copy()
        self.pref = None
        self.stream_loss = np.zeros(3)
        self.loss = 0.

    def options(self, alias: str) -> np.ndarray:
        """[3,3] name distributions using only closed lessons. Labels have no numeric order."""
        ids = [i for i,k in enumerate(self.aliases) if k==alias]
        def marginal(i):
            a = self.read(i)
            return a[:3]+a[3:6]
        old = UNIFORM
        if len(ids)>1 and self.mode!='no_old':
            old = sum(marginal(i) for i in ids[:-1])/(len(ids)-1)
        latest = marginal(ids[-1]) if ids else UNIFORM
        return np.stack([latest,old,UNIFORM])

    def begin(self, alias: str) -> None:
        require(self.active is None and isinstance(alias,str) and alias,'bad lesson')
        self.credit = (UNIFORM.copy() if self.mode=='fixed' else
                       (1.-SHARE)*self.credit+SHARE*UNIFORM)
        source = self.options(alias)
        self.pref = np.tile(source,(1,2))*.5
        self.post = self.credit@self.pref
        self.active = alias
        self.count = 0
        self.cards = []
        self.stream_loss.fill(0.)
        self.loss = 0.
        self.memory()
        self.verify()

    def update(self, delta: np.ndarray, answer: int) -> list:
        """Predictive likelihoods precede the per-source posterior steps and uniform floor."""
        require(self.active is not None and len(self.cards)<8 and delta.shape==(3,)
                and np.isfinite(delta).all() and type(answer) is int and answer in (0,1),'bad update')
        evidence = probability((2*answer-1)*delta)
        probs = self.pref@evidence
        mix = float(self.credit@probs)
        self.loss -= np.log(mix)
        self.stream_loss -= np.log(probs)
        self.credit = self.credit*probs/mix
        self.pref = .997*self.pref*evidence/probs[:,None]+.003/6
        # Smoothing is affine, so this simultaneously verifies the merged single-update form.
        step = super().update(delta,answer)
        require(np.max(np.abs(self.credit@self.pref-self.post))<1.e-10,'mixture disagreement')
        return step

    def seal(self) -> None:
        super().seal()
        self.pref = None

    def memory(self) -> int:
        """Persistent and live numerical arrays, including the three shadow losses."""
        amount = super().memory()+self.credit.nbytes+self.stream_loss.nbytes
        if self.pref is not None:
            amount += self.pref.nbytes
        self.peak = max(self.peak,amount)
        return amount


def actor(mode: str, direct: bool=False) -> Compact:
    if mode in ('latest','solo'):
        return Compact('bank' if mode=='latest' else 'solo',direct=direct)
    return Recall(mode,direct)
