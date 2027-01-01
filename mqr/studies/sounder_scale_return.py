"""Sparse, disagreement-directed monitoring and audited recall of a prior version."""
from __future__ import annotations

from mqr.studies.shore_go import DIST
from mqr.studies.shoal_scale import Offer, answer, locations
from mqr.studies.sounder_scale import Controller

MODES = ("review","sparse","target","recall","blind")


def challenge(pair: tuple[int,int], votes: int, width: int, archive: int) -> float:
    """Estimate P(1) using visible votes and a uniform-board marginal for missing lags."""
    a,b = pair
    def bit(j: int) -> float:
        return float((votes>>(2*j))&1) if j<width else prior
    if archive>=0 and (archive<width or (width==32 and archive>=16)):
        return float(answer(votes,archive))
    prior = sum(row[b]<row[a] or (row[b]==row[a] and b<a) for row in DIST)/100
    if archive>=0:
        if archive<16:
            return bit(archive)
        j,k,r = locations(archive)
        gate = bit(24+r)
        return (1-gate)*bit(j)+gate*bit(8+k)
    near = (votes&0x5555).bit_count()/8
    mid = ((votes>>16)&0x5555).bit_count()/8 if width>=16 else prior
    gate = ((votes>>48)&0x5555).bit_count()/8 if width==32 else prior
    return (near+mid+(1-gate)*near+gate*mid)/3


class Survey(Controller):
    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__("review")
        self.mode = mode
        self.fast: set[bytes] = set()

    def act(self, pairs: list[tuple[int,int]]) -> Offer:
        if self.stage!="watch" or self.mode=="review" or self.done:
            return super().act(pairs)
        if self.pending is not None or self.moves!=32+2*self.step or self.step>=16 or len(pairs)!=6:
            raise ValueError("Missing reply or bad menus")
        if self.step%4!=0:
            self.step += 1
            self.cost["actions"] += 1
            self.pending = ()
            return Offer(answer(self.main.votes(pairs[0]),self.action_code),None,None)
        if self.mode=="sparse":
            return super().act(pairs)
        self.step += 1
        self.cost["actions"] += 1
        scores = []
        labels = []
        for p in pairs:
            v = self.main.votes(p)
            q = challenge(p,v,self.main.width,self.archive)
            guess = answer(v,self.current)
            scores.append(1.-q if guess else q)
            labels.append(guess)
        j = max(range(6),key=scores.__getitem__)
        self.pending = (labels[j],None)
        return Offer(labels[0],j,labels[j])

    def receipt(self, correct: bool | None) -> None:
        assessing = self.tag in self.fast and self.stage=="check"
        super().receipt(correct)
        if correct is None:
            return
        if assessing and self.done:
            self.fast.remove(self.tag)
            self.cost["fast_"+self.result] += 1
            if self.result!="accept":
                self.r.mode = "learn"
        if self.result!="alarm" or self.archive<0 or self.mode not in ("recall","blind"):
            return
        self.cost["bypass"] += 1
        if self.mode=="recall":
            self.fast.add(self.tag)
            self.r.candidate = self.archive
            self.r.mode = "check"
        else:
            # Blind comparator changes next game's record but cannot add hidden lags now.
            self.r.route,self.r.prior = self.r.prior,self.r.route
            self.r.mode = "watch"
            self.current = self.archive
            self.result = "blind"

