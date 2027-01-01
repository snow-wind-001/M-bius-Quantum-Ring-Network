"""Trade an action receipt for either a meaning update or a function update, never both."""
from __future__ import annotations

from math import log
import numpy as np

from mqr.studies.keel_agent import Offer
from mqr.studies.shore_agent import Student
from mqr.studies.shore_route import Routed
from mqr.studies.shore_sleep import Reversible


class Dialogue(Student):
    """Per-phrase direction correction using high-confidence rows of a learned function."""
    def __init__(self, calibration: str = 'correct'):
        super().__init__()
        if calibration not in ('correct','off','zero','given'):
            raise ValueError('Bad calibration mode')
        self.calibration = calibration
        self.odds,self.votes = {},{}
        self.review = None

    def belief(self, phrase: str, margin: float) -> float:
        return self.odds.get(phrase,0. if self.calibration=='zero' else float(np.clip(margin,-2.,2.)))

    def decide(self, name: str, key: np.ndarray, index: int, text: str, margin: float,
               pair: tuple[int,int]) -> Offer:
        if not text.strip() or not np.isfinite(margin):
            raise ValueError('Unusable instruction')
        odds = self.belief(text,margin)
        offer = super().offer(name,key,index,odds<0,pair)
        row = self.read(name)[index]
        if (self.calibration in ('off','given') or abs(odds)>=5.6 or
                row.max()<.95 or self.book[name].receipts[index]<2):
            return offer
        _,_,options,choice,_ = self.pending
        near = 1-options if odds<0 else options
        prob = .06+.88*float(near@row)
        self.review = text,odds,log(prob/(1.-prob))
        self.pending = name,index,options,choice,True
        return Offer(choice,True,'meaning',offer.candidates)

    def settle(self, correct: bool | None, *, skip: bool = False) -> str:
        if self.review is None:
            super().settle(correct,skip=skip)
            return 'skipped' if skip else 'reuse' if correct is None else 'update'
        if skip:
            super().settle(correct,skip=True)
            self.review = None
            return 'skipped'
        if type(correct) is not bool:
            raise ValueError('Expected a paid Boolean')
        text,old,scale = self.review
        _,_,_,choice,_ = self.pending
        y = choice^int(not correct)
        super().settle(None,skip=True)
        self.odds[text] = old+(2*y-1)*scale
        self.votes[text] = self.votes.get(text,0)+1
        self.review = None
        self.paid += 1
        return 'meaning'

    def decline(self) -> None:
        self.settle(None,skip=True)


class FullDialogue(Dialogue, Routed):
    """Same interpretation policy, with all earlier functions eligible for reweighting."""


class CompactDialogue(Dialogue, Reversible):
    """Rebuild inactive proposals from immutable snapshots on the next request."""
