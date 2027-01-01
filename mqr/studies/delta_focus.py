"""Learn a distribution of useful prior calls from previous paid evidence only."""
from __future__ import annotations

import numpy as np

from mqr.studies.delta_agent import Evidence
from mqr.studies.delta_teach import Curious


class Weighted(Evidence):
    rule = 'soft'

    def odds(self, lift: np.ndarray) -> np.ndarray:
        return lift.prod(1)*self.proposal


class Focus(Curious):
    """Credit existing functions when a new skill has used them. Repeated names do not pay twice."""
    def __init__(self):
        super().__init__('soft')
        self.usage = {}
        self.promoted = set()

    def new_skill(self, archive: list, depth: int) -> Weighted:
        # Student.activate constructs on a shallow draft and commits after the numerical checks.
        self.usage = self.usage.copy()
        self.promoted = self.promoted.copy()
        for name,_ in archive:
            if name in self.promoted:
                continue
            self.promoted.add(name)
            previous = self.book[name]
            _,scores = previous.posterior()
            for path,weight in zip(previous.source,scores[:-1],strict=True):
                for w in path:
                    self.usage[w] = self.usage.get(w,0.)+float(weight)
        t = Weighted.begin(archive,depth)
        total = .25*len(archive)+sum(self.usage.values())
        freq = {w:(.25+self.usage.get(w,0.))/total for w,_ in archive}
        probs = np.array([freq[v[0]]*(freq[v[1]] if len(v)>1 else 1.) for v in t.source])
        t.proposal = probs/probs.sum() if len(probs) else probs
        return t

    def payload(self) -> dict:
        return dict(**super().payload(),frequencies=8*len(self.usage),
                    priors=sum(t.proposal.nbytes for t in self.book.values()))


def finished(m: np.ndarray, tolerance: float = .08) -> bool:
    """Posterior row error proxy for a uniform future address request."""
    return float(1.-m.max(axis=1).mean())<=tolerance
