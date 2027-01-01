"""E24 prior and admission ablations, holding observation, state and labels fixed."""
import numpy as np

from mqr.studies.lagoon_scale import Bank, COUNT, REQUIRES, Race, Student
from mqr.studies.lagoon_scale_pack import PhaseBank

ARMS = ('base', 'known', 'strict', 'both', 'phase')


class Competition(Race):
    def __init__(self, known: int, strict: bool):
        super().__init__()
        self.strict = strict
        if known.bit_count() >= 3:
            selected = (REQUIRES[32:] & (255-known)) == 0
            self.score[32:] = np.log(.30/(COUNT-32) + .30*selected/selected.sum())

    def update(self, ids: np.ndarray, votes: np.ndarray, y: int) -> tuple[int, bool]:
        best, ok = super().update(ids, votes, y)
        if ok and self.strict:
            ok = bool(np.sum(np.exp(self.score-self.score[best])) <= 1./.995)
        return best, ok


def memory(mode: str) -> Bank:
    if mode not in ARMS:
        raise ValueError(mode)
    return PhaseBank() if mode == 'phase' else Bank('packed5')


class Candidate(Student):
    def __init__(self, mode: str):
        super().__init__('packed5')
        self.bank = memory(mode)
        self.mode = mode

    def contest(self) -> Competition:
        known = self.kept() if self.mode in ('known', 'both', 'phase') else 0
        return Competition(known, self.mode in ('strict', 'both', 'phase'))

