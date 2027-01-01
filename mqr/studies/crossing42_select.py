"""Question choice under a six-class belief. No answer enters these criteria."""
from __future__ import annotations

import numpy as np

from mqr.studies.crossing42_student import L, R, gain, probability


def accuracy_gain(gaps: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """One-step model Bayes improvement averaged over fresh responses to all menu pairs."""
    if gaps.ndim!=2 or gaps.shape[1]!=3 or prior.shape!=(6,) or len(gaps)==0:
        raise ValueError('expected [comparisons,3] gaps, [6] probabilities')
    if not (np.isfinite(gaps).all() and np.all(prior>=0.) and abs(prior.sum()-1.)<1.e-10):
        raise ValueError('invalid gaps or belief')
    q = probability(gaps)
    centered = (2*q-1)*prior
    total = centered.sum(1)
    yes = q@centered.T
    no = total[None,:]-yes
    return .5*(np.abs(yes)+np.abs(no)-np.abs(total)[None,:]).mean(1)


def choose(values: np.ndarray, prior: np.ndarray, mode: str) -> int:
    """Return a single index among the 120 point pairs, before any reply."""
    if values.shape!=(16,3):
        raise ValueError('expected [16,3] utilities')
    if mode=='first':
        return 0
    gap = values[R]-values[L]
    measure = {'risk':accuracy_gain,'info':gain}[mode]
    return int(np.argmax(np.round(measure(gap,prior),10)))
