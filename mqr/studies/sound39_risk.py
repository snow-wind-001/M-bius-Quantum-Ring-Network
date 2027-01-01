"""E39 decision risk of a binary answer for 91 other pairs of the 16 visible moves."""
from __future__ import annotations

import numpy as np

from mqr.studies.estuary38_student import HYP, L, R, likelihood, require

SEPARATE = ((L[:,None]!=L) & (R[:,None]!=R) & (L[:,None]!=R) & (R[:,None]!=L))


def gains(x: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """[16,3] scaled scores, [128] hypotheses. Targets independent given hypothesis."""
    require(x.shape==(16,3) and np.isfinite(x).all() and prior.shape==(len(HYP),)
            and abs(prior.sum()-1.)<1.e-9 and prior.min()>=0.,'risk query')
    prob = likelihood(x[R]-x[L])
    signed = prob-.5
    before = signed @ prior
    after = (prob*prior) @ signed.T
    drop = np.abs(after)+np.abs(before-after)-np.abs(before)
    return np.sum(np.maximum(drop,0.)*SEPARATE,axis=1)/91.
