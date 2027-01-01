"""E14 post-hoc. Sum predictions over all segmentations with constant state on a given task."""
from __future__ import annotations

import numpy as np

from mqr.studies.harbor_rule import TABLES, TRI, parts


def vote(mask: np.ndarray, signs: np.ndarray, code: int, bias: float) -> tuple:
    """Count paths by true vote count for a published code. No answer supervision.

    mask [N,P-1], signs [N,P-1,4] use candidate events starting at each pair.
    Return [N] action and [N,4] integer masses. Ties use the original prompt bias.
    """
    if (mask.dtype.kind!='b' or mask.ndim!=2 or mask.shape[1] >= 50
            or signs.shape != (*mask.shape,4) or not np.isin(signs,(-1,1)).all()
            or not abs(bias)<1):
        raise ValueError('Invalid start mask, atom scores or bias')
    column, op, direction = parts(code)
    axes = dict(divmod(int(j),4) for j in TRI[column])
    prev = np.zeros((len(mask),6,4),dtype=np.int64)
    prev[:,0,0] = 1
    cur = prev.copy()
    for j in range(mask.shape[1]):
        nxt = cur.copy()
        for slot in range(5):
            viable = mask[:,j]
            if slot in axes:
                positive = signs[:,j,axes[slot]] > 0
                nxt[:,slot+1,1:] += (viable & positive)[:,None]*prev[:,slot,:-1]
                viable = viable & ~positive
            nxt[:,slot+1] += viable[:,None]*prev[:,slot]
        prev,cur = cur,nxt
    counts = cur[:,5]
    if not counts.sum(1).all():
        raise ValueError('No admissible five-event paths')
    return np.where(counts @ (direction*TABLES[op]) + bias >= 0, 1, -1), counts
