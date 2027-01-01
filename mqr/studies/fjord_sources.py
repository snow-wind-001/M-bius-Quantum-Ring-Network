"""Reuse selection based on previous downstream credit and independent evidence."""
from __future__ import annotations

import numpy as np

from mqr.studies.fjord_agent import Diagnostic, Lesson, Separate


class SourceLesson(Lesson):
    """Smooth historical path usage so an idle primitive can still be discovered."""
    def __init__(self, text: str, raw: float, sources: list, usage: dict,
                 share: float, fixed: bool = False):
        super().__init__(text,raw,sources,
                         {w:min(3.,usage.get(w,0.))+.34 for w,_ in sources},share,fixed)


class Sources(Diagnostic):
    lesson_type = SourceLesson

    def _old(self) -> list:
        if self.mode=='local':
            return []
        def value(w):
            t = self.bank.stats[w]
            return (min(self.usage.get(w,0.),3.)+.4)*max(.1,1.-t.state.risk)**8/(1.+t.state.paths.sum())
        selected = sorted(reversed(self.bank.stats),key=value,reverse=True)[:16]
        return [(w,self.bank.stats[w].state.address.round(10).argmax(1)) for w in selected]


class Combined(Sources,Separate):
    pass
