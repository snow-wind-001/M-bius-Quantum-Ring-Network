"""Learn which history addresses went together without any source teaching."""
from __future__ import annotations

import numpy as np

from mqr.studies.fjord_scale import BANDS, INDEX, Learner, Race, lags_of, masses

METHODS = ('local', 'global', 'flat', 'restart', 'local32', 'global32', 'plain32')


def components(saved: set[int]) -> list[set[int]]:
    """Connected components on learned ternary edges, ignoring direction."""
    groups = []
    for k in sorted(saved):
        if k < 64:
            continue
        edge = set(lags_of(k))
        keep = []
        for group in groups:
            if edge.isdisjoint(group):
                keep.append(group)
            else:
                edge.update(group)
        groups = keep + [edge]
    return groups


def local_masses(ids: np.ndarray, saved: set[int], policy: str) -> np.ndarray:
    p = masses(ids, saved, policy)
    groups = components(saved)
    if not groups:
        return p
    select = ids >= 64
    a, b, c = INDEX[ids[select]].T
    # Of 0.50 assigned to reuse, keep 0.15 global and route 0.35 through components.
    probabilities = .15/2048 + .3*(p[select]-.15/2048)
    for group in groups:
        axes = np.zeros(32)
        for band in BANDS:
            members = sorted(group.intersection(band))
            axes[members] = 1./len(members)
        probabilities += (.175/len(groups))*axes[a]*axes[b]*axes[c]
    p[select] = probabilities
    return p


class LocalRace(Race):
    prior = staticmethod(local_masses)


class Student(Learner):
    """Same observation and acceptance policy, only the pre-trial prior is varied."""
    def __init__(self, method: str):
        if method not in METHODS:
            raise ValueError('Unknown study arm')
        actual = {'local': 'transfer', 'global': 'transfer',
                  'local32': 'fifo32', 'global32': 'fifo32'}
        super().__init__(actual.get(method, method))
        if method.startswith('local'):
            self.contest = LocalRace

