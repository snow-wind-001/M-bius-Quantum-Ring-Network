"""E38. Learn an axial distribution of preferences from post-action binary feedback."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_engine import L, R, require
from mqr.studies.berth_student import DIAG, SnapshotRing
from mqr.studies.cove_student import BASIS, Q
from mqr.studies.harbor_engine import AVERAGE, KERNEL

ANGLE = np.arange(64)*np.pi/32.
HYP = np.column_stack([np.repeat(np.cos(ANGLE),2),np.repeat(np.sin(ANGLE),2),np.tile([-1.,1.],64)])
AXIS = ANGLE[:32]
K = len(AXIS)
PARAMS = HYP.shape[1]
MASS = np.repeat(np.exp(7.*np.cos(2.*(AXIS[:,None]-ANGLE[None,:]))),2,axis=1)
CONDITIONAL = .88*MASS/MASS.sum(1,keepdims=True)+.12/len(HYP)
GRID = np.stack([np.arange(100)%10,np.arange(100)//10],1)/4.5-1.
SIZE = K*PARAMS+4
PRICE = .035
SCALE = 4.
MODES = ('bank','solo','free','offset','now','no_field','flat')


def features(ring: SnapshotRing, query: tuple, pts: list) -> np.ndarray:
    """Public menu [16,3]. Approximate ownership from visible stones without teacher access."""
    lag,j = query
    require(len(pts)==len(set(pts))==16 and j in (0,1,2),'menu')
    board,_ = ring.read(lag)
    stones = np.asarray(board.board,float)
    proxy = np.tanh(1.15*stones + 1.5*(KERNEL[2]@stones)/(1.+KERNEL[2]@np.abs(stones)))
    if j:
        proxy = (AVERAGE if j==1 else DIAG) @ proxy
    return np.column_stack([GRID[pts],.9*proxy[pts]])


def simplex(x: np.ndarray) -> np.ndarray:
    """Project a finite vector onto unit mass, nonnegative coordinates."""
    ordered = np.sort(x)[::-1]
    offsets = (np.cumsum(ordered)-1.)/np.arange(1,len(x)+1)
    shift = offsets[ordered>offsets][-1]
    return np.maximum(x-shift,0.)


def protect(raw: np.ndarray, previous: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple:
    """Project onto simplex and old halfspaces a @ p >= b. Retain the prior on failure."""
    require(np.isfinite(raw).all() and raw.min()>=0. and abs(raw.sum()-1.)<1.e-10,'probability')
    if len(b)==0 or (a @ raw >= b).all():
        return raw,0
    require((a @ previous >= b-1.e-9).all(),'unsafe old state')
    v = raw.copy()
    corrections = np.zeros((len(a)+1,len(v)))
    norm = np.sum(a*a,1)
    for step in range(1,257):
        before = v
        for i,row in enumerate(a):
            u = v+corrections[i]
            v = u+max(0.,b[i]-row@u)/norm[i]*row
            corrections[i] = u-v
        u = v+corrections[-1]
        v = simplex(u)
        corrections[-1] = u-v
        if np.max(abs(v-before))<1.e-11 and np.min(a@v-b)>-1.e-11:
            return v,step
    return previous.copy(),-1


class Book:
    """Store conditional task means and one old halfspace per packet. Six phases per ring."""

    def __init__(self, direct: bool = False):
        self.direct = direct
        self.keys = {}
        self.blocks = []

    def add(self, key: tuple, matrix: np.ndarray, row: np.ndarray, bound: float) -> None:
        packet = np.r_[matrix.ravel(),row,bound]
        require(key not in self.keys and matrix.shape==(K,3) and row.shape==(3,)
                and np.isfinite(packet).all() and bound>=0.,'packet')
        i,j = divmod(len(self.keys),6)
        if j==0:
            self.blocks.append(np.zeros((6,SIZE)))
        if self.direct:
            self.blocks[i][j] = packet
        else:
            self.blocks[i] = Q @ self.blocks[i]+np.outer(BASIS[0],packet)
        self.keys[key] = i,j

    def read(self, key: tuple) -> tuple:
        i,j = self.keys[key]
        age = min(6,len(self.keys)-6*i)-1-j
        packet = self.blocks[i][j] if self.direct else BASIS[age] @ self.blocks[i]
        return packet[:-4].reshape(K,3).copy(), packet[-4:-1].copy(),float(packet[-1])

    def constraints(self) -> tuple:
        rows,bounds = [],[]
        for key in self.keys:
            m,a,b = self.read(key)
            if b>1.e-10:
                rows.append(m @ a)
                bounds.append(b)
        return np.asarray(rows).reshape(-1,K),np.asarray(bounds)


def comparison(x: np.ndarray, w: np.ndarray, pts: list, i: int, j: int) -> int:
    delta = (x[j]-x[i])@w
    return int(delta>1.e-12 or (abs(delta)<=1.e-12 and pts[j]<pts[i]))


def likelihood(x: np.ndarray) -> np.ndarray:
    """Approximate binary response for one or several comparison vectors."""
    return .5+.5*np.tanh((SCALE*.5)*(x @ HYP.T))


class Student:
    """Sequential hierarchical filter. Only paid bits update the [32,128] conditional beliefs."""

    def __init__(self, mode: str='bank', direct: bool=False):
        require(mode in MODES,'mode')
        self.mode = mode
        self.book = Book(direct)
        self.p = np.full(K,1./K)
        self.key = None
        self.peak = 0

    def memory(self) -> int:
        """Numeric arrays retained between actions, without temporary query matrices."""
        size = self.p.nbytes+sum(x.nbytes for x in self.book.blocks)
        if self.key is not None:
            size += sum(x.nbytes for x in (self.cond,self.a,self.b,*self.cards))
        self.peak = max(self.peak,size)
        return size

    def begin(self, key: tuple) -> None:
        require(self.key is None and key not in self.book.keys,'course in progress or already known')
        self.key = key
        self.cond = CONDITIONAL.copy()
        if self.mode=='solo':
            self.p = np.full(K,1./K)
        if self.mode=='offset' and self.book.keys:
            self.cond = np.roll(self.cond,K//2,axis=0)
        self.a,self.b = self.book.constraints()
        if self.mode in ('free','solo'):
            self.a,self.b = np.empty((0,K)),np.empty(0)
        self.cards = []
        self.memory()

    def mean(self) -> np.ndarray:
        require(self.key is not None,'no new task')
        return self.p @ self.cond @ HYP if self.cards else np.zeros(3)

    def recall(self, key: tuple) -> np.ndarray:
        return self.p @ self.book.read(key)[0]

    def gain(self, x: np.ndarray) -> np.ndarray:
        """Expected squared movement of the posterior mean for each of the 120 public pairs."""
        require(x.shape==(16,3) and np.isfinite(x).all() and self.key is not None,'offer')
        prob = self.p @ self.cond
        like = likelihood(x[R]-x[L])
        r = like @ prob
        cross = (like*prob) @ (HYP-prob@HYP)
        return (cross*cross).sum(1)/np.maximum(r*(1.-r),1.e-14)

    def choose(self, x: np.ndarray, pts: list, review: tuple | None=None) -> tuple:
        require(len(pts)==16 and len(set(pts))==16,'menu')
        order,gain,buy = 0,0.,False
        if review is None:
            values = self.gain(x)
            best = int(np.argmax(np.round(values,11)))
            gain = float(values[best])
            buy = gain >= PRICE
            if buy:
                order = best
            w = self.mean()
        else:
            w = self.recall(review)
        i,j = int(L[order]),int(R[order])
        return [i,j],comparison(x,w,pts,i,j),buy,gain

    def update(self, delta: np.ndarray, bit: int) -> tuple:
        """One signed point-pair difference [3]. No encodings of unasked actions are retained."""
        require(self.key is not None and delta.shape==(3,) and np.isfinite(delta).all()
                and type(bit) is int and bit in (0,1),'receipt')
        signed = (2*bit-1)*delta
        before = self.mean()
        joint = self.cond * likelihood(signed)
        evidence = joint.sum(1)
        require(np.min(evidence)>0.,'impossible observation')
        local = joint/evidence[:,None]
        proposal = self.p*evidence
        proposal /= proposal.sum()
        next_p,iters = protect(proposal,self.p,self.a,self.b)
        require(np.min(self.a @ next_p-self.b,initial=0.) >= -1.e-9,'protected margin')
        movement = float(np.linalg.norm(next_p-self.p))
        self.p,self.cond = next_p,local
        self.cards.append(signed)
        self.memory()
        return [float(np.linalg.norm(self.mean()-before)),movement,iters]

    def seal(self) -> float:
        require(self.key is not None,'no active lesson')
        w = self.mean()
        matrix = self.cond @ HYP
        if self.mode=='solo' or not self.cards:
            matrix = np.tile(w,(K,1))
        pairs = [(a@w,a) for a in self.cards if a@w>1.e-8]
        margin,row = min(pairs,key=lambda v:v[0]) if pairs else (0.,np.zeros(3))
        self.book.add(self.key,matrix,row,float(margin*.5))
        self.memory()
        self.key = None
        del self.cond,self.cards,self.a,self.b
        return float(margin)
