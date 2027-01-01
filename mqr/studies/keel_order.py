"""E16. Input-conditioned orthogonal and finite-state order encoders."""
from __future__ import annotations

from itertools import combinations, permutations

import numpy as np

MAPS = np.asarray(list(permutations(range(4))), dtype=np.int8)
PROFILES = np.asarray([[1 if x in p else -1 for x in range(4)]
                       for p in combinations(range(4), 2)], dtype=np.int8)
ARMS = ('givens', 'commute', 'givens_write', 'commute_write', 'skew', 'discrete', 'recent')


def plane(i: int, j: int, angle: float) -> np.ndarray:
    """5D column convention. Exact signed permutations at integer quarter-turns."""
    c, s = np.cos(angle), np.sin(angle)
    if angle%(np.pi/2)==0:
        c, s = round(c), round(s)
    q = np.eye(5)
    q[i,i] = q[j,j] = c
    q[i,j],q[j,i] = -s,s
    return q


def operators(mode: str) -> np.ndarray:
    """Return four 5x5 Givens products, one per effective black landing region."""
    q = []
    for j in range(4):
        if mode=='givens':
            op = plane(j,4,np.pi)@plane(j,(j+1)%4,np.pi/2)
        elif mode=='commute':
            shift = plane(2,3,np.pi/2)@plane(1,2,np.pi/2)@plane(0,1,np.pi/2)
            op = np.linalg.matrix_power(shift,j+1)
        elif mode=='skew':
            op = plane(j,4,.47+.23*j)@plane(j,(j+1)%4,.79+.11*j)
        else:
            raise ValueError(mode)
        q.append(op)
    return np.stack(q)


Q = {k:operators(k) for k in ('givens','commute','skew')}
WRITES = .25*np.eye(5)[:4]


def events(moves: np.ndarray) -> np.ndarray:
    """Recover equal-length event words from [rows, plies], ignoring white and files 4,5."""
    if (moves.ndim!=2 or not moves.shape[0] or moves.shape[1]%2 or
            moves.dtype.kind not in 'iu' or np.any((moves<0)|(moves>=100))):
        raise ValueError('Expected 10x10 board histories')
    black = moves[:,::2]
    mask = (black%10!=4)&(black%10!=5)
    n = mask.sum(1)
    if n[0]<2 or not (n==n[0]).all():
        raise ValueError('Expected at least two effective events and equal lengths')
    points = black[mask].reshape(len(black),-1)
    return (2*(points>=50)+(points%10>5)).astype(np.int8)


def terminal(x: np.ndarray, mode: str) -> np.ndarray:
    """Return a 5-vector per event word. Only the input region, never its target, enters."""
    if mode not in ARMS or x.ndim!=2 or x.shape[1]<2 or x.dtype.kind not in 'iu' or (
            (x<0)|(x>3)).any():
        raise ValueError('Unknown encoder or invalid words')
    if mode=='recent':
        last = np.full(len(x),-1,dtype=np.int8)
        for r in x.T:
            prev, last = last,r
        return np.column_stack((np.eye(4)[prev],last/3.))
    if mode=='discrete':
        state = np.zeros(len(x),dtype=np.int8)
        for r in x.T:
            other = (r+1)%4
            state = np.where(state==r,other,np.where(state==other,r,state))
        return np.eye(5)[state]
    op = Q[mode.removesuffix('_write')]
    h = np.zeros((len(x),5))
    h[:,0] = 1.
    for r in x.T:
        h = (op[r] @ h[:,:,None])[:,:,0]
        if mode.endswith('_write'):
            h += WRITES[r]
    return h


class Readout:
    """Regularized least squares over [state, 1]. A verdict always follows prediction."""
    def __init__(self):
        self.inverse = np.eye(6)
        self.w = np.zeros(6)
        self.pending = None

    def predict(self, h: np.ndarray) -> np.ndarray:
        return np.where(h @ self.w[:5]+self.w[5]>=0.,1,-1)

    def offer(self, h: np.ndarray, row: int) -> np.ndarray:
        if self.pending is not None or not 0<=row<len(h):
            raise ValueError('Cannot start another purchase')
        a = self.predict(h)
        self.pending = np.append(h[row],1.),int(a[row])
        return a

    def settle(self, correct: bool) -> float:
        if type(correct) is not bool or self.pending is None:
            raise ValueError('No matching verdict')
        x,a = self.pending
        y = a if correct else -a
        d = self.inverse @ x
        k = d/(1+x @ d)
        delta = k*(y-x @ self.w)
        self.inverse -= np.outer(k,d)
        self.w += delta
        self.pending = None
        return float(np.linalg.norm(delta))


def concepts(x: np.ndarray, mode: str) -> np.ndarray:
    """[row, 24 hidden maps, 6 balanced questions]. Query all shadow operators."""
    if mode not in ('givens','discrete'):
        raise ValueError(mode)
    words = MAPS[:,x].reshape(-1,x.shape[1])
    z = terminal(words,mode)[:,:4]@PROFILES.T
    if not (np.abs(z)==1).all():
        raise ArithmeticError('Invalid marker state')
    return z.reshape(24,len(x),6).transpose(1,0,2).astype(np.int8)


class CandidateBank:
    """Buy the most balanced action, certify only exact agreements, seal old readouts."""
    def __init__(self, transfer: bool):
        self.transfer = transfer
        self.possible = np.ones(len(MAPS),dtype=bool)
        self.sealed = {}
        self.current = None
        self.alive = None
        self.pending = None

    def begin(self, key: int) -> None:
        if self.current is not None or key in self.sealed:
            raise ValueError('Unsealed or already registered')
        self.current = key
        prior = self.possible if self.transfer else np.ones_like(self.possible)
        self.alive = np.repeat(prior[:,None],len(PROFILES),axis=1)

    def predict(self, key: int, scores: np.ndarray) -> np.ndarray:
        active = self.alive if self.current==key else self.sealed[key]
        return np.where(scores[:,active].sum(1)>=0,1,-1)

    def offer(self, scores: np.ndarray) -> tuple[np.ndarray,int | None]:
        if self.current is None or self.pending is not None:
            raise ValueError('Missing task or unresolved interaction')
        votes = scores[:,self.alive].sum(1)
        pred = np.where(votes>=0,1,-1)
        row = int(np.argmin(np.abs(votes)))
        if abs(votes[row])==self.alive.sum():
            return pred,None
        self.pending = scores[row].copy(),int(pred[row])
        return pred,row

    def settle(self, correct: bool) -> None:
        if type(correct) is not bool or self.pending is None:
            raise ValueError('No matching verdict')
        scores,pred = self.pending
        keep = self.alive & (scores==(pred if correct else -pred))
        if not keep.any():
            raise ArithmeticError('No consistent hypothesis')
        self.alive = keep
        self.pending = None

    def seal(self) -> None:
        if self.current is None or self.pending is not None:
            raise ValueError('Missing task or unresolved interaction')
        self.sealed[self.current] = self.alive.copy()
        if self.transfer:
            self.possible &= self.alive.any(1)
        self.current = self.alive = None
