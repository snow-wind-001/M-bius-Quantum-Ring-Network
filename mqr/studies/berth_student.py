"""E37. Qwen selects a time and a measurement. Paid observations update a protected field."""
from __future__ import annotations

import numpy as np

from mqr.go import GoBoard
from mqr.studies.arc_engine import L, R, require
from mqr.studies.buoyant_engine import DIST
from mqr.studies.cove_engine import complement, optimize, transport
from mqr.studies.cove_student import Q, BASIS
from mqr.studies.harbor_engine import prior
from mqr.studies.keel_agent import Delay
from mqr.studies.pier_engine import D, REG, gradient, inputs

# Dyadic orthonormal frame and conjugated signed shift. Rotation and overwrite are distinct.
FRAME = np.eye(4) - .5*np.outer([1,1,1,-1],[1,1,1,-1])
SHIFT = np.roll(np.eye(4), 1, axis=0)
SHIFT[0,-1] = -1.
TURN = FRAME @ SHIFT @ FRAME.T
DIAG = (DIST == 2).astype(float)
DIAG /= DIAG.sum(axis=1,keepdims=True)
POLICIES = ('keep', 'reset', 'fresh', 'spin', 'free')


class SnapshotRing:
    """Four times × (100 stones, 8 recent moves), sampled before acting every fourth ply."""

    def __init__(self, direct: bool = False):
        self.direct = direct
        self.state = np.zeros((4,108))
        self.last = 4

    def push(self, board: GoBoard, delay: Delay) -> None:
        n = len(board.move_history)
        require(n == self.last+4 and len(delay.rows)==8 and min(delay.rows)>0, 'nonsequential sample')
        row = np.asarray(board.board + delay.rows, float)
        if self.direct:
            self.state = np.vstack((row, self.state[:-1]))
        else:
            u = FRAME[:,0]
            rotated = TURN @ self.state
            self.state = rotated + np.outer(u, row - u @ rotated)
        self.last = n

    def read(self, lag: int) -> tuple:
        require(0 <= lag <= 2 and self.last >= 8+4*lag, 'missing lag')
        v = self.state[lag] if self.direct else FRAME[:,lag] @ self.state
        require(np.array_equal(v, np.rint(v)), 'non-integral memory')
        s = v[:100]
        b = GoBoard.from_stones(10,black=np.flatnonzero(s>0),white=np.flatnonzero(s<0))
        d = Delay(8)
        d.rows = v[100:].astype(int).tolist()
        return b,d


def design(board: GoBoard, delay: Delay, points: list, view: int) -> np.ndarray:
    """[16,106] public input. Historical candidates may previously have been occupied."""
    require(len(points)==len(set(points))==16 and view in (0,1,2), 'spatial query')
    if view < 2:
        return inputs(board,delay,points)[view].copy()
    # Gather only the required diagonal neighbors via the unchanged E35 feature extractor.
    op = DIAG[points]
    positions = np.flatnonzero(op.sum(0))
    values = []
    for start in range(0, len(positions), 16):
        subset = positions[start:start+16].tolist()
        pad = [p for p in range(100) if p not in subset][:16-len(subset)]
        values.append(inputs(board, delay, subset+pad)[0,:len(subset)])
    return op[:,positions] @ np.concatenate(values)


class Archive:
    """Six columns per block. Each archived row has the field and up to three constraints."""

    def __init__(self, direct: bool = False):
        self.direct = direct
        self.blocks = []
        self.keys = {}

    def add(self, key: tuple, w: np.ndarray, rows: np.ndarray) -> None:
        require(key not in self.keys and w.shape==(D,) and rows.shape==(len(rows),D)
                and len(rows)<=3 and np.isfinite(w).all() and np.isfinite(rows).all(), 'packet')
        j = len(self.keys)
        block, pos = divmod(j,6)
        if pos == 0:
            self.blocks.append(np.zeros((6,4*D)))
        value = np.zeros((4,D))
        value[0] = w
        value[1:len(rows)+1] = rows
        if self.direct:
            self.blocks[-1][pos] = value.ravel()
        else:
            self.blocks[-1] = Q @ self.blocks[-1] + np.outer(BASIS[0],value.ravel())
        self.keys[key] = (block,pos,len(rows))

    def read(self, key: tuple) -> tuple:
        k,pos,n = self.keys[key]
        age = min(6,len(self.keys)-6*k)-pos-1
        flat = self.blocks[k][pos] if self.direct else BASIS[age] @ self.blocks[k]
        item = flat.reshape(4,D)
        return item[0].copy(), item[1:n+1].copy()

    def constraints(self) -> np.ndarray:
        if not self.keys:
            return np.empty((0,D))
        return np.concatenate([self.read(key)[1] for key in self.keys])


class Field:
    """Transfer the local Hessian between lessons. The student never receives task numbers."""

    def __init__(self, mode: str, seed: int = 0, direct: bool = False):
        require(mode in POLICIES, 'policy')
        self.mode, self.seed = mode, seed
        self.archive = Archive(direct)
        self.w = prior(D)
        self.h = REG*np.eye(D)
        self.current = None
        self.peak = 0
        self.drift = 0.
        self.updates = 0

    def begin(self, key: tuple) -> None:
        require(self.current is None and key not in self.archive.keys,'unfinished or repeated lesson')
        self.current = key
        if self.mode == 'fresh':
            self.w = prior(D)
        self.center = self.w.copy()
        self.c = self.archive.constraints()
        if self.mode in ('fresh','free'):
            self.c = np.empty((0,D))
        self.z = complement(self.c)
        if self.mode in ('reset','fresh'):
            self.h = REG*np.eye(D)
        elif self.mode=='spin' and self.archive.keys:
            r = transport(self.c, 100*self.seed+len(self.archive.keys))
            self.h = r @ self.h @ r.T
        self.base = self.h.copy()
        self.cards = []
        self.measure()

    def measure(self) -> int:
        total = sum(a.nbytes for a in self.archive.blocks) + self.w.nbytes + self.h.nbytes
        if self.current is not None:
            total += sum(a.nbytes for a in (self.c,self.z,self.base,self.center))
            total += sum(a.nbytes+b.nbytes for a,b in self.cards)
        self.peak = max(total, self.peak)
        return total

    def value(self, x: np.ndarray) -> float:
        """Expected change in log precision within the feasible subspace before grading."""
        require(self.current is not None and x.shape==(16,D), 'invalid offer')
        f = x[R]-x[L]
        p = .5*(1.-np.tanh(2.*(f@self.w)))
        # Factor the 120 differences through the 16 menu scores.
        v = p*(1.-p)/120.
        graph = np.zeros((16,16))
        graph[L,R] = graph[R,L] = -v
        graph[np.diag_indices(16)] = -graph.sum(axis=1)
        a = x @ self.z
        h = self.z.T @ self.h @ self.z
        sign, gain = np.linalg.slogdet(np.eye(16)+graph @ (a @ np.linalg.solve(h, a.T)))
        require(sign>0 and np.isfinite(gain) and gain>=-1.e-8,'invalid novelty')
        return float(max(gain,0.))

    def learn(self, x: np.ndarray, ranks: list) -> tuple:
        """Refit a paid prefix. Reject malformed receipts and invalid numerical proposals."""
        require(self.current is not None and x.shape==(16,D) and np.isfinite(x).all()
                and len(ranks)==16 and all(type(r) is int and 0<=r<16 for r in ranks)
                and set(ranks)==set(range(max(ranks)+1)), 'invalid card')
        paid = self.cards+[(x.copy(),np.array(ranks,np.uint8))]
        features = np.stack([a for a,_ in paid])
        r = np.stack([b for _,b in paid]).astype(int)
        y = np.sign(r[:,R]-r[:,L])
        f = (features[:,R]-features[:,L])[y!=0]
        y = y[y!=0].astype(float)
        w, iters, residual, cuts = optimize(self.center,self.base,self.c,f,y)
        _, h = gradient(w,self.center,self.base,f,y)
        drift = float(np.max(abs(self.c @ (w-self.center)),initial=0.))
        require(drift<1.e-9 and np.isfinite(w).all() and np.isfinite(h).all(),'invalid update')
        size = float(np.linalg.norm(w-self.w))
        self.w,self.cards,self.h = w,paid,h
        self.drift = max(self.drift,drift)
        self.updates += 1
        self.measure()
        return size, iters, residual, cuts

    def recall(self, key: tuple) -> np.ndarray:
        snapshot,_ = self.archive.read(key)
        return snapshot if self.mode=='fresh' else (snapshot+self.w)*.5

    def seal(self) -> int:
        require(self.current is not None,'nothing to commit')
        # Correct low-margin actual decisions only. Independence is checked against all old rows.
        candidates = [x[1]-x[0] for x,r in self.cards
                      if ((x[1]-x[0]) @ self.w)*(int(r[1])-int(r[0]))>0]
        rows = np.empty((0,D))
        if self.mode not in ('fresh','free'):
            for v in sorted(candidates, key=lambda a:abs(a@self.w)):
                if np.linalg.cond(np.vstack((self.c,rows,v))) < 1.e4:
                    rows = np.vstack((rows,v))
                if len(rows)==3:
                    break
        self.archive.add(self.current,self.w,rows)
        self.measure()
        self.current = None
        self.cards.clear()
        del self.c, self.z, self.center, self.base
        return len(rows)
