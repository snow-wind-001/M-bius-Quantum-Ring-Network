"""Public prefix statistics for the stopping controller, no future answers."""
from __future__ import annotations

import numpy as np

from mqr.studies.estuary38_student import HYP, L, R, likelihood, require
from mqr.studies.sound39_student import Pupil, SCALE, transform

MIN_PAID = 2
CAP = 5
COLUMNS = ('paid', 'inverse', 'angular_spread', 'sign_spread', 'entropy', 'peak',
           'gain', 'vote_disagreement', 'margin', 'flip', 'step', 'predictive_spread')


def describe(student: Pupil, x: np.ndarray, ij: list, gain: float) -> tuple:
    """Features [12], projected pair deltas [120,3] and pre-answer predictions [120]."""
    n = len(student.cards)
    require(n >= MIN_PAID and x.shape == (16, 6), 'premature or invalid stop input')
    data = transform(x, student.maps[student.key]) * SCALE
    delta = data[R] - data[L]
    prob = student.p @ student.cond
    mean = prob @ HYP
    margin = delta @ mean
    act = margin > 1.e-12
    raw = delta @ HYP.T
    vote = (raw > 1.e-12) @ prob
    # Both hypothetical responses, before any constraint projection.
    r = likelihood(data[ij[1]] - data[ij[0]])
    weighted = np.stack([1.-r, r])*prob
    mass = weighted.sum(1)
    require(mass.min() > 0., 'response support')
    after = (weighted / mass[:, None]) @ HYP
    flips = ((after @ delta.T > 1.e-12) != act).mean(1)
    vector = np.array([
        n, 1./n, 1.-mean[:2]@mean[:2], 1.-mean[2]**2,
        -prob@np.log(np.maximum(prob, 1.e-300)), prob.max(), gain,
        np.where(act, 1.-vote, vote).mean(), np.mean(np.abs(margin) < .2),
        mass @ flips, mass @ np.linalg.norm(after-mean, axis=1), mass.prod(),
    ])
    require(np.isfinite(vector).all() and len(vector)==len(COLUMNS), 'nonfinite stop features')
    return vector, delta, act
