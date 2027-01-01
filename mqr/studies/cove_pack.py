"""Lossless binary disagreement counts for dormant E36 memories with a fixed lapse rate."""
from __future__ import annotations

import math

import numpy as np

from mqr.studies.cove_student import WIDTH, FORMS, NOISE, normalize

BYTES = 3 + 8*FORMS + 6*WIDTH//8


def freeze(axis: int, lag: int, pi: np.ndarray, discrepancies: np.ndarray, n: int) -> bytes:
    """Encode one course without retaining questions or labels, at most 32 responses."""
    if not (0 <= axis < 6 and 0 <= lag < 6 and 1 <= n <= 32):
        raise ValueError('Invalid count or address')
    if pi.shape != (FORMS,) or not (pi > 0).all() or not abs(pi.sum()-1) < 1.e-10:
        raise ValueError('Expected a normalized prior')
    if (discrepancies.shape != (WIDTH,) or discrepancies.dtype.kind not in 'iu' or
            (discrepancies < 0).any() or (discrepancies > n).any()):
        raise ValueError('Invalid count')
    bits = (discrepancies.astype('u1')[:,None] >> np.arange(6)) & 1
    return bytes((axis,lag,n)) + pi.astype('<f8').tobytes() + np.packbits(bits).tobytes()


def thaw(blob: bytes) -> tuple[int, np.ndarray]:
    """Return the board axis and the original [312 probabilities, 13 log marginal likelihoods]."""
    if len(blob) != BYTES:
        raise ValueError('Corrupt lesson length')
    axis, lag, n = blob[:3]
    pi = np.frombuffer(blob, '<f8', FORMS, 3)
    counts = np.unpackbits(np.frombuffer(blob, 'u1', offset=3+8*FORMS)).reshape(-1,6) @ (1 << np.arange(6))
    if freeze(axis, lag, pi, counts, n) != blob:
        raise ValueError('Invalid binary record')
    log_like = counts*math.log(NOISE) + (n-counts)*math.log1p(-NOISE)
    time = np.full(6, .008)
    time[lag] = .96
    like = np.exp(log_like.reshape(FORMS, 4, 6)) * time / 4
    marginal = np.log(like.sum((1,2)))
    return axis, np.r_[normalize((pi[:,None,None]*like).ravel()), marginal]
