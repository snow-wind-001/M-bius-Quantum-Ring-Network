"""Late readout of five unmarked four-move events on the black-white pair clock."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoy_delay import BlockFilter, signatures


def decode(mask: np.ndarray, number: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For [N,T-1] legal starts of 2-pair events return counts and two legal [N,K] paths."""
    if (mask.ndim != 2 or mask.dtype.kind != 'b' or not 1 <= number <= 5
            or mask.shape[1] >= 50):
        raise ValueError('Use a Boolean start mask for at most 50 pairs and 1 to 5 events')
    n, width = mask.shape
    pairs = width+1
    f = np.zeros((n,pairs+1,number+1),dtype=np.int64)
    b = np.zeros_like(f)
    f[:,:,0] = b[:,:,0] = 1
    for j in range(width):
        f[:,j+2,1:] = f[:,j+1,1:] + mask[:,j,None]*f[:,j,:-1]
        i = width-1-j
        b[:,i,1:] = b[:,i+1,1:] + mask[:,i,None]*b[:,i+2,:-1]
    total = b[:,0,-1]
    if not (total > 0).all() or not np.array_equal(total, f[:,-1,-1]):
        raise ValueError('No non-overlapping sequence of the required length')
    weights = mask[:,:,None] * f[:,:width,:-1] * b[:,2:,-2::-1]
    if not (weights.sum(1) == total[:,None]).all():
        raise ArithmeticError('Missing or duplicated segment paths')
    # Invalid paths remain negative even after adding at most five bonuses.
    score = np.full_like(b, -10**12)
    score[:,:,number] = 0
    take = np.zeros_like(weights,dtype=bool)
    for j in range(width-1,-1,-1):
        use = weights[:,j]+score[:,j+2,1:]
        skip = score[:,j+1,:-1]
        take[:,j] = mask[:,j,None] & (use >= skip)
        score[:,j,:-1] = np.where(take[:,j],use,skip)
    paths = []
    for select in (np.broadcast_to(mask[:,:,None],weights.shape),take):
        pos = np.zeros(n, dtype=int)
        chosen = np.empty((n,number),dtype=int)
        for slot in range(number):
            feasible = select[:,:,slot] & (np.arange(width) >= pos[:,None])
            if not feasible.any(1).all():
                raise ArithmeticError('Backtrack failed')
            chosen[:,slot] = feasible.argmax(1)
            pos = chosen[:,slot]+2
        paths.append(chosen)
    return total,*paths


def select(gate: BlockFilter, moves: np.ndarray) -> tuple:
    """Input [N,T] physical moves only, stride 2, no segment indices or masks."""
    if moves.ndim != 2 or moves.shape[1] % 2 or not 20 <= moves.shape[1] <= 100:
        raise ValueError('An even history of 20 to 100 moves is required')
    candidates = np.stack([moves[:,j:j+4] for j in range(0,moves.shape[1]-2,2)], axis=1)
    flags = ((signatures(candidates) == gate.value) | ~gate.keep).all(2)
    count, greedy, best = decode(flags)
    def gather(path: np.ndarray) -> np.ndarray:
        return candidates[np.arange(len(moves))[:,None],path].reshape(len(moves),20)
    return count, gather(greedy), gather(best)
