"""E40B. Learn actual spatial ownership and changes from binary comparisons."""
from __future__ import annotations

import numpy as np

from mqr.studies.berth_dialog import project
from mqr.studies.cove_dialog import givens
from mqr.studies.cove_student import BASIS, Q
from mqr.studies.estuary38_student import AVERAGE, DIAG, KERNEL, L, R, SnapshotRing, require
from mqr.studies.sound39_student import maps_for

D = 8
RIDGE = 4.
PRICE = .15
PRIOR = np.r_[np.full(4,.25),np.zeros(4)]
ARMS = ('bank','solo','weights')


def fields(board) -> np.ndarray:
    """[100,8] signed local, diffuse and stone influences, no player or target metadata."""
    s = np.array(board.board,dtype=float)
    a = AVERAGE@s
    distant = KERNEL[4]@s/(1.+KERNEL[4]@np.abs(s))
    return np.column_stack([maps_for(board),s,a,np.tanh(2.*a),np.tanh(2.*distant)])


def views(snapshots: np.ndarray, query: tuple, points: list) -> np.ndarray:
    """[times,100,8] visible maps to [16,8] temporal reading or current level."""
    t,s = query
    x = snapshots[0]-snapshots[t] if t else snapshots[0]
    return x[points] if s==0 else (AVERAGE if s==1 else DIAG)[points]@x


def menu(ring: SnapshotRing, query: tuple, points: list) -> np.ndarray:
    """A student can recover history exclusively through the public ring."""
    t,s = query
    require(t in (0,1,2) and s in (0,1,2) and len(set(points))==len(points)==16,'query')
    keys = (0,t) if t else (0,)
    maps = np.stack([fields(ring.read(k)[0]) for k in keys])
    return views(maps,(int(t>0),s),points)


def unit(x: np.ndarray) -> np.ndarray:
    """Cap the length at one, damping changes with norm below 0.30."""
    return x/np.maximum(.30,np.linalg.norm(x,axis=-1,keepdims=True))


class Change:
    """Learn a protected 8D filter. Direct controls use FIFO, table and a dense precision."""

    def __init__(self, mode: str='bank', direct: bool=False):
        require(mode in (*ARMS,'free'),'mode')
        self.mode = mode
        self.direct = direct
        self.w = PRIOR.copy()
        self.blocks = []
        self.keys = {}
        self.key = None
        self.rows = []
        self.cards = []
        self.peak = 0
        self.reset()

    def reset(self) -> None:
        self.r = (RIDGE if self.direct else np.sqrt(RIDGE))*np.eye(D)
        self.b = RIDGE*self.w

    def memory(self) -> int:
        size = sum(a.nbytes for a in [self.w,self.r,self.b,*self.blocks,*self.cards])
        size += sum(a.nbytes+8 for a,_ in self.rows)
        self.peak = max(size,self.peak)
        return size

    def read(self,key: tuple) -> tuple:
        block,j = divmod(self.keys[key],6)
        age = min(6,len(self.keys)-block*6)-1-j
        row = self.blocks[block][j] if self.direct else BASIS[age] @ self.blocks[block]
        return row[:D].copy(), row[D:2*D].copy(),float(row[-1])

    def recall(self,key: tuple) -> np.ndarray:
        old,_,_ = self.read(key)
        return old if self.mode=='solo' else .5*(self.w+old)

    def begin(self,key: tuple) -> None:
        require(self.key is None and key not in self.keys,'invalid course')
        self.key = key
        if self.mode=='solo':
            self.w = PRIOR.copy()
        if self.mode in ('weights','solo'):
            self.reset()
        self.rows = []
        for old in self.keys:
            _,z,m = self.read(old)
            if m>1.e-9 and self.mode not in ('free','solo'):
                self.rows.append((z,m))
        self.memory()

    def solve(self,x: np.ndarray) -> np.ndarray:
        return np.linalg.solve(self.r,x) if self.direct else np.linalg.solve(
            self.r,np.linalg.solve(self.r.T,x))

    def choose(self,x: np.ndarray,review: tuple | None=None) -> tuple:
        """Public [16,8] -> point pair, action, purchase and pre-answer index."""
        require(x.shape==(16,D) and np.isfinite(x).all(),'menu')
        if review is not None:
            return [0,1],int((x[1]-x[0])@self.recall(review)>1.e-12),False,0.
        require(self.key is not None,'no lesson')
        z = unit(x[R]-x[L])
        leverage = (self.solve(z.T).T*z).sum(1)
        score = leverage/(1.+5.*(z@self.w)**2)
        j = int(np.argmax(np.round(score,10)))
        gain = float(score[j])
        buy = gain>=PRICE
        i = j if buy else 0
        pair = [int(L[i]),int(R[i])]
        return pair,int((x[pair[1]]-x[pair[0]])@self.w>1.e-12),buy,gain

    def update(self,d: np.ndarray,answer: int) -> list:
        require(self.key is not None and d.shape==(D,) and np.isfinite(d).all()
                and type(answer) is int and answer in (0,1),'receipt')
        z = unit(d)*(2*answer-1)
        if self.direct:
            self.r += np.outer(z,z)
        else:
            givens(self.r,z)
        self.b += z
        raw = self.solve(self.b)
        nxt,k,slack = project(raw,self.solve,self.rows)
        require(slack>=-1.e-9 and np.isfinite(nxt).all(),'protected update')
        out = [float(np.linalg.norm(nxt-self.w)),float(np.linalg.norm(raw-self.w)),k]
        self.w = nxt
        self.cards.append(z)
        self.memory()
        return out

    def seal(self) -> float:
        require(self.key is not None,'already sealed')
        good = [z for z in self.cards if z@self.w>2.e-9]
        z = min(good,key=lambda a:round(float(a@self.w),10)) if good else np.zeros(D)
        floor = float(.5*z@self.w)
        packet = np.r_[self.w,z,floor]
        j = len(self.keys)%6
        if not j:
            self.blocks.append(np.zeros((6,2*D+1)))
        if self.direct:
            self.blocks[-1][j] = packet
        else:
            self.blocks[-1] = Q @ self.blocks[-1]+np.outer(BASIS[0],packet)
        self.keys[self.key] = len(self.keys)
        self.key = None
        self.memory()
        self.rows.clear()
        self.cards.clear()
        return floor
