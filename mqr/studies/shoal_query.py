"""Batched query search over legal menus for the 3-role 512-hypothesis model."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from mqr.studies.lagoon_agent import Offer, decode, outputs
from mqr.studies.lagoon_guard import StudentWithGuard
from mqr.studies.shoal_agent import Revisable
from mqr.studies.shore_go import DIST, State

DISTANCES = np.asarray(DIST, dtype=np.int32)
# Keep the original six pairs in their original order. Remaining pairs are unordered.
BASE = [(2*i, 2*i+1) for i in range(6)]
INDEX = np.array(BASE + [p for p in combinations(range(12), 2) if p not in BASE])


def expand(menus: list) -> list[tuple[int, int]]:
    if len(menus) != 6:
        raise ValueError("Expected exactly six original pairs")
    positions = [p for pair in menus for p in pair]
    if len(set(positions)) != 12 or len(positions) != 12:
        raise ValueError("Expected twelve distinct points")
    return [tuple(p) for p in np.asarray(positions, dtype=int)[INDEX].tolist()]


def forecast(state: State, mass: np.ndarray, choices: list) -> np.ndarray:
    """Probabilities for n queries from the two pairwise marginals of P[a,b,c]."""
    if state.width != 32 or state.filled != 32:
        raise ValueError("Need full public history")
    points = np.concatenate(state.banks).astype(np.int32)-1
    p, q = np.asarray(choices, dtype=int).T
    d = DISTANCES[points]
    left, right = d[:,p], d[:,q]
    preference = ((right < left) | ((right == left) & (q < p))).T.astype(float)
    a, b, c = preference[:,:8], preference[:,8:16], preference[:,24:]
    return ((a @ mass.sum(1))*(1.-c) + (b @ mass.sum(0))*c).sum(1)


class Wide:
    """Extend the public list in place so the referee sees the committed question."""

    def act(self, menus: list[tuple[int, int]]) -> Offer:
        if self.pending is not None:
            raise ValueError('Waiting for feedback')
        if self.settled:
            return super().act(menus)
        choices = expand(menus)
        menus.extend(choices[6:])
        p = forecast(self.state, self.mass, choices)
        values = np.minimum(p, 1.-p)
        j = int(np.round(values, 13).argmax())
        self.meter['action'] += 1
        self.meter['menus'] += len(choices)
        self.t += 1
        action = decode(self.state.votes(choices[0]), self.q)
        floor = min(.04, .1*(1.-float(self.mass.max())))
        if self.n>=8 and values[j]<floor and self.t-self.n<=10:
            self.pending = (None,None)
            return Offer(action,None,None)
        v = self.state.votes(choices[j])
        guess = decode(v,self.q)
        self.pending = (outputs(v),guess)
        self.meter['remixed'] += int(j>=6)
        return Offer(action,j,guess)


class Dialogue(Wide, Revisable):
    """Expanded questions with a protected online student."""


class RidgeDialogue(Wide, StudentWithGuard):
    """Expanded questions with the E24 kernel ridge control."""

