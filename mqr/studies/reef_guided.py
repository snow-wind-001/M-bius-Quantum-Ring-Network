"""Choose a paid counterfactual question, while still playing the unfiltered move."""
from __future__ import annotations

from heapq import heapify, heappop, heappush
import random

import numpy as np

from mqr.studies.buoyant_agent import bits
from mqr.studies.dune_agent import DIST, IMAGE, DEPTHS
from mqr.studies.reef_stream import Stream

ARMS = ('guided','count','first','passive','late_guided','frozen','queue')
DISTANCES = np.asarray(DIST,dtype=np.int16)


def length(weights: list[float]) -> float:
    """Weighted binary prefix cost for positive, possibly unnormalized weights."""
    q = weights.copy()
    heapify(q)
    total = 0.
    while len(q)>1:
        mass = heappop(q)+heappop(q)
        total += mass
        heappush(q,mass)
    return total


def select(votes: np.ndarray, weights: np.ndarray, arm: str) -> int | None:
    """Return a question index for [questions, feasible programs], without teacher scores."""
    eligible = np.flatnonzero(votes.any(1)&~votes.all(1))
    if not len(eligible):
        return None
    if arm=='first':
        return int(eligible[0])
    if arm=='count':
        return int(min(eligible,key=lambda j:abs(int(votes[j].sum())*2-len(weights))))
    def score(j):
        a = weights[votes[j]].tolist()
        b = weights[~votes[j]].tolist()
        return round(length(a)+length(b),12),round(abs(sum(a)-sum(b)),12)
    return int(min(eligible,key=score))


class Guided(Stream):
    """Give the teacher only the committed question. Do not condition the played pair on it."""

    def __init__(self, arm: str='guided'):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(arm if arm in ('queue','frozen') else 'stream')
        self.choice = arm
        self.review = None

    def request(self, board, pair: tuple, rng: random.Random, menu) -> tuple[int,bool]:
        """Run on the board before the student plays. Store votes for the queried pair only."""
        a,pay = super().offer(pair)
        self.review = None
        if self.choice=='passive':
            if pay:
                self.review = (pair,a,0)
            return a,pay
        if self.mask.bit_count()==1:
            assert not pay
            return a,pay
        options = [pair]+[tuple(menu(board,rng,2)) for _ in range(15)]
        self.count['pairs'] += len(options)
        idx = np.array(list(bits(self.mask)))
        history = [v-1 for bank in self.state.banks for v in bank]
        refs = np.array([history[DEPTHS[k//8]-1] for k in idx])
        assert np.all(refs>=0)
        d = DISTANCES[IMAGE[idx%8,refs]]
        x,y = np.array(options).T
        da,db = d[:,x].T,d[:,y].T
        votes = (db<da) | ((db==da) & (y<x)[:,None])
        winner = int(np.argmax(idx==self.guess.best))
        assert int(votes[0,winner])==a
        j = select(votes,self.prior[idx]/self.prior[idx].sum(),self.choice)
        if j is None:
            assert not self.pending[2]
            return a,False
        answer = int(votes[j,winner])
        mask = sum(1<<int(k) for k in idx[votes[j]])
        self.review = (options[j],answer,j)
        self.pending = (mask,answer,True)
        self.count['alternative'] += int(set(pair)!=set(options[j]))
        return a,True
