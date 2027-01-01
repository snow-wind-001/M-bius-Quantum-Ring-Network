"""Reclaim likelihood blocks only after a finite, fully checked state replacement."""
from __future__ import annotations

import numpy as np

from mqr.studies.cove_student import BASIS as BASIS_ROW
from mqr.studies.crossing42_compact import Compact
from mqr.studies.quay44_memory import Lexical, MAPS, evolve, likelihood, require

LIMIT = 1.e-10


class Foldable(Lexical):
    """Under the fixed transition, two [27] vectors determine all future priors."""

    def __init__(self, related: bool = True):
        super().__init__(related)
        self.rolling: tuple[np.ndarray,np.ndarray] | None = None
        self.attempts = 0
        self.folded_at: int | None = None
        self.resident_with_candidate = 0
        self.error: float | None = None

    def memory(self) -> int:
        cost = super().memory()
        if self.rolling is not None:
            cost += sum(v.nbytes for v in self.rolling)
        self.peak = max(self.peak,cost)
        return cost

    def next_map(self) -> np.ndarray:
        if self.rolling is None:
            return super().next_map()
        current,total = self.rolling
        return evolve(current,total,len(self.aliases),self.base)

    def message(self, index: int) -> np.ndarray:
        if self.rolling is not None:
            raise IndexError('individual likelihoods no longer retained')
        return super().message(index)

    def proposal(self, last: np.ndarray) -> tuple:
        """Derive a candidate by a chronological scan of the current message blocks."""
        state,total = self.base.copy(),np.zeros_like(self.base)
        for j,key in enumerate([*self.aliases,self.active]):
            prior = evolve(state,total,j,self.base)
            if j == len(self.aliases):
                before = prior
                previous = state.copy(),total.copy()
                value = last
            else:
                value = self.message(j)
            state = prior*value[MAPS[:,self.keys[key]]]
            state /= state.sum()
            total += state
        return before,state,total,previous

    def admission(self, before: np.ndarray, state: np.ndarray, total: np.ndarray,
                  previous: tuple) -> bool:
        """Check a second independent calculation, including each old output and anchor."""
        n = len(self.aliases)
        for a,size in ((before,1),(state,1),(total,n+1),(previous[0],1),(previous[1],n)):
            if (a.shape != self.base.shape or not np.isfinite(a).all()
                    or a.min()<0. or abs(a.sum()-size)>LIMIT):
                return False
        # Reconstruct the old two-coordinate records by whole-block projection.
        prior = self.base.copy()
        accum = np.zeros_like(prior)
        for j,key in enumerate(self.aliases):
            block,k = divmod(j,6)
            row = BASIS_ROW[min(6,n-6*block)-1-k]
            x,y = (self.messages[block].T@row)
            observation = np.array([x,y,1.-x-y])
            value = prior*observation[MAPS[:,self.keys[key]]]
            posterior = value/value.sum()
            accum += posterior
            prior = .8*posterior+.15*self.base+(.05/(j+1))*accum
            old = self.read(j)
            w = self.recall(j)
            if (not np.isfinite(old).all() or not np.isfinite(w).all()
                    or np.max(np.abs(w-(old[:3]-old[3:6])))>LIMIT
                    or abs(w@old[6:9]-old[9])>LIMIT):
                return False
        if not n:
            return False
        previous_error = np.stack((posterior-previous[0],accum-previous[1]))
        # Use full 6x6 transitions for the most recent replies, not the reverse scan.
        start = np.tile(np.eye(3),(1,2))*.5
        for card in self.cards:
            response = .03+.94/(1.+np.exp(-12*np.r_[card,-card]))
            start = (start*response)@(.997*np.eye(6)+.0005)
        evidence = start.sum(1)
        value = prior*evidence[MAPS[:,self.keys[self.active]]]
        expected = value/value.sum()
        errors = np.stack([prior-before,expected-state,accum+expected-total,*previous_error])
        self.error = float(np.max(np.abs(errors)))
        return self.error<=LIMIT

    def seal(self) -> None:
        require(self.active is not None and self.cards,'empty lesson')
        n = len(self.aliases)
        if self.rolling is None:
            next_bytes = (n//6+1)*6*2*self.base.itemsize
            if next_bytes <= 2*self.base.nbytes:
                return super().seal()
            self.attempts += 1
            before,current,total,previous = self.proposal(likelihood(self.cards))
            self.resident_with_candidate = max(self.resident_with_candidate,
                                                 self.memory()+current.nbytes+total.nbytes)
            if not self.admission(before,current,total,previous):
                return super().seal()
            # The original evidence remains intact until the old archive has been checked.
            if n%6 == 0:
                self.resident_with_candidate = max(self.resident_with_candidate, self.memory()
                    +current.nbytes+total.nbytes+6*8*self.base.itemsize)
            Compact.seal(self)
            self.rolling = current,total
            self.folded_at = n+1
            self.messages.clear()
        else:
            msg = likelihood(self.cards)
            updated = self.next_map()*msg[MAPS[:,self.keys[self.active]]]
            updated /= updated.sum()
            total = self.rolling[1]+updated
            Compact.seal(self)
            self.rolling = updated,total
        self.memory()
