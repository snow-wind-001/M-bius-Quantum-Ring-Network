"""E22. Compete old explanations against a fresh learner on exactly the same receipts."""
from __future__ import annotations

import numpy as np

from mqr.studies.delta_teach import entropy
from mqr.studies.estuary_agent import Diagnostic, Lesson


class Limited(Lesson):
    """Regularize prior odds only. Downstream evidence can overturn the preference."""
    def __init__(self, text: str, raw: float, sources: list, usage: dict,
                 share: float, fixed: bool = False):
        super().__init__(text,raw,sources,usage,min(.16,share),fixed)


class Cautious(Diagnostic):
    lesson_type = Limited


class Separate(Diagnostic):
    """Buy a diagnostic when the reference learner predicts different preferences."""
    def priorities(self, values: np.ndarray, votes: np.ndarray) -> tuple:
        score,role = super().priorities(values,votes)
        t = self.current
        if not len(t.maps) or not t.paid or self.mode=='fixed':
            return score,role
        other = Lesson(t.text,t.raw,[],{},.5).infer(t.counts,t.paid)
        fresh = (.5+.5*other.signed@(2.*votes.T-1.)).clip(0.,1.)
        gain = entropy(.5*(values+fresh))-.5*(entropy(values)+entropy(fresh))
        return score+1.5*gain,role


class Contest(Separate):
    lesson_type = Limited

