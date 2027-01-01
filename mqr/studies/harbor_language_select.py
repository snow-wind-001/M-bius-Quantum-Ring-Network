"""A blind prequential selector. Input contains no curriculum or command identifiers."""
from __future__ import annotations

from collections import deque

import numpy as np

from mqr.studies.harbor_language import Guard
from mqr.studies.relay_language import unit

MODES = ('freeze','continue','project','expand')


class Selector:
    """Adaptive bank over fixed two-option feature gaps. Eight old and eight conflict references."""

    def __init__(self, dim: int = 3072):
        self.base = Guard(dim)
        self.old = []
        self.new = deque(maxlen=8)
        self.active = 'initial'
        self.shadow = {}
        self.errors = deque(maxlen=4)
        self.pending = None
        self.paid = 0

    def _novel(self, gap: np.ndarray) -> np.ndarray:
        if not self.new:
            return np.zeros(gap.shape[:-1],bool)
        old = np.abs(gap @ unit(np.stack(self.old)).T).max(-1)
        fresh = np.abs(gap @ unit(np.stack(self.new)).T).max(-1)
        return fresh > old + 1.e-12

    def _score(self, gap: np.ndarray, mode: str) -> np.ndarray:
        score = gap @ self.base.w
        if mode not in self.shadow:
            return score
        alt = gap @ self.shadow[mode].w
        return np.where(self._novel(gap),alt,score) if mode=='expand' else alt

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Read immutable [batch,2,dim] features, ties always select the first alternative."""
        return (self._score(features[:,0]-features[:,1],self.active) < 0).astype(int)

    def offer(self, features: np.ndarray, actions: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Commit 32 first decisions, keeping only the purchased rows for updates."""
        if self.pending is not None:
            raise RuntimeError('Outstanding prediction')
        if (features.shape != (2,len(self.base.w)) or not np.isfinite(features).all()
                or actions.shape != (2,32) or not (np.abs(actions)==1).all()
                or rows.shape != (2,) or rows.dtype.kind not in 'iu' or not 0 <= rows[0] < rows[1] < 32):
            raise ValueError('Malformed transaction')
        gap = features[0]-features[1]
        options = [int(self._score(gap,m)<0) for m in MODES]
        pick = options[0 if not self.shadow else MODES.index(self.active)]
        self.pending = (features.copy(),actions[:,rows].copy(),pick,options)
        return actions[pick].copy()

    def _switch(self) -> dict:
        old = np.stack(self.old)
        changes = [int(((self._score(old,m)<0) != (old @ self.base.w<0)).sum()) for m in MODES]
        loss = np.sum(np.array(self.errors),axis=0).tolist() if self.errors else [0]*4
        self.active = min((m for m,c in zip(MODES,changes) if c==0),
                          key=lambda m:loss[MODES.index(m)])
        return dict(disagreements=changes,loss=loss)

    def settle(self, verdict: list[bool]) -> dict:
        """Update from the two post-commit verdicts. No correct-option input."""
        if self.pending is None:
            raise RuntimeError('Submit predictions first')
        verdict = np.asarray(verdict)
        if verdict.shape != (2,) or verdict.dtype.kind != 'b':
            raise ValueError('Two Boolean verdicts required')
        f,paid,pick,choices = self.pending
        y = np.where(verdict,paid[pick],-paid[pick])
        mistakes = (paid != y).sum(1)
        informative = (mistakes==0).sum() == 1
        gap = f[0]-f[1]
        steps,stats = {},{}
        old_mode = self.active

        def update(model):
            # These counterfactuals only use purchased signs and pre-commit features.
            model.pending = f,paid,model.choose(f)
            return model.settle((paid[model.choose(f)] == y).tolist())['step']

        if not self.shadow:
            steps['initial'] = update(self.base)
            if informative:
                self.old.append(gap)
            if len(self.old) == 8:
                d = len(self.base.w)
                self.shadow = {'continue':Guard(d,self.base.w),
                               'project':Guard(d,self.base.w,self.old[:4]),'expand':Guard(d)}
        else:
            self.errors.append(mistakes[choices].tolist())
            conflict = informative and mistakes[choices[0]] > 0
            for name,r in self.shadow.items():
                if name!='expand' or conflict or self._novel(gap):
                    steps[name] = update(r)
            if conflict:
                self.new.append(gap)
        if self.shadow:
            stats = self._switch()
        self.pending = None
        self.paid += 2
        return dict(before=old_mode,after=self.active,choice=pick,options=choices,
                    evidence=len(self.old),recent=len(self.new),steps=steps,**stats)
