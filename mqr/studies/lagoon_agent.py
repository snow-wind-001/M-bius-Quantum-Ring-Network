"""E24. Online protected semantic readout. The API accepts continuous cues only."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
import math

import numpy as np

from mqr.studies.inlet_agent import MASKS
from mqr.studies.lagoon_loop import load
from mqr.studies.shore_go import State

ARMS = ('semantic','cold','late','fixed','queue','nearest','free','lexical','scramble','ridge')
BANDS = (0,8,24)
TEMP = np.array([0.,3.,8.,16.,32.])
LIMIT = 48
DIM = 1024
OFF = np.array(BANDS)
EYE = np.eye(8)
for a in (TEMP,OFF,EYE):
    a.setflags(write=False)


@lru_cache(maxsize=1)
def embeddings() -> dict[str,np.ndarray]:
    return load()


@lru_cache(maxsize=100)
def ngrams(text: str) -> np.ndarray:
    """Label-free signed hash of surface character n-grams, no training corpus."""
    x = np.zeros(DIM)
    t = ' '+text.lower()+' '
    for n in (2,3,4):
        for i in range(len(t)-n+1):
            k = int.from_bytes(blake2b(t[i:i+n].encode(),digest_size=4).digest(),'little')
            x[k%DIM] += 1 if k%2048<1024 else -1
    return x/np.linalg.norm(x)


def encode(texts: tuple[str,...], arm: str = 'semantic') -> np.ndarray:
    """Extract 3 x d rows, independent of the other messages or their order."""
    return np.stack([ngrams(t) if arm=='lexical' else embeddings()[t] for t in texts])


def outputs(votes: int) -> np.ndarray:
    """512 answers over all hidden address triplets, shape [8,8,8]."""
    bits = (np.uint64(votes)>>MASKS)&1
    return np.where(bits[None,None,24:],bits[None,8:16,None],bits[:8,None,None]).astype(bool)


def decode(votes: int, q: tuple[int,...]) -> int:
    route = (votes>>(2*q[2]))&1
    return (votes>>(2*q[route]))&1


def choice(mass: np.ndarray) -> tuple:
    a,z = divmod(int(mass.argmax()),64)
    return a,8+z//8,24+z%8


@dataclass
class Block:
    """A block of at most eight rank-one corrections to eight action scores."""
    basis: np.ndarray
    factors: np.ndarray
    used: int = 0

    @classmethod
    def create(cls) -> Block:
        return cls(np.zeros((8,DIM)),np.zeros((8,8)))

    def size(self) -> int:
        return self.basis.nbytes+self.factors.nbytes


class Readout:
    """Grow one orthogonal direction per independent, certified semantic input."""
    def __init__(self, arm: str):
        self.arm = arm
        self.blocks: list[Block] = []
        self.path = 0.
        self.min_residual = 1.
        self.certified = 0
        self.refusals = 0
        self.weights = np.full(len(TEMP),1./len(TEMP))
        self.cross = 0.
        self.regularized = np.empty((0,0)) if arm=='ridge' else None

    def arrays(self):
        for b in self.blocks:
            yield b.basis[:b.used], b.factors[:b.used]

    def scores(self, x: np.ndarray) -> np.ndarray:
        """For [n,1024] keys return [n,8] scores. No lookup by ID or message equality."""
        if self.arm in ('nearest','ridge') and self.blocks:
            k = np.vstack([u for u,v in self.arrays()])
            y = np.vstack([v for u,v in self.arrays()])
            if self.arm=='ridge':
                return ((x@k.T)@self.regularized)@y
            d = x@k.T
            j = d.argmax(1)
            return y[j]*d[np.arange(len(x)),j,None]
        ans = np.zeros((len(x),8))
        for u,v in self.arrays():
            ans += (x@u.T)@v
        return ans

    def begin(self, x: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        z = self.scores(x[None,:])[0]
        logits = TEMP[:,None]*(z-z.max())
        probs = np.exp(logits)
        probs /= probs.sum(1,keepdims=True)
        mix = self.weights@probs
        if self.arm=='fixed':
            mix = probs[3]
        if self.arm=='cold':
            mix = probs[0]
        return .98*mix+.02/8,probs

    def propose(self, x: np.ndarray, label: int) -> tuple | None:
        """No state change. Project only when the three readouts can jointly commit."""
        r = x.copy()
        if self.arm not in ('nearest','free','ridge'):
            for _ in range(2):
                for u,v in self.arrays():
                    r -= (u@r)@u
        norm = float(np.linalg.norm(r))
        old = self.scores(x[None,:])[0]
        if norm<1.e-6:
            return (None,None,0.) if int(old.argmax())==label else None
        target = EYE[label]
        if self.arm not in ('nearest','ridge'):
            target = (target-old)/norm
        return r/norm,target,norm

    def commit(self, proposal: tuple, probs: np.ndarray, label: int) -> None:
        u,v,norm = proposal
        self.certified += 1
        credit = self.weights*probs[:,label]
        self.weights = .95*credit/credit.sum()+.05/len(TEMP)
        if u is None:
            return
        self.min_residual = min(self.min_residual,norm)
        self.path += float(np.linalg.norm(v))
        if self.arm not in ('nearest','ridge'):
            for a,_ in self.arrays():
                self.cross = max(self.cross,float(np.max(abs(a@u)))*float(np.linalg.norm(v)))
        if not self.blocks or self.blocks[-1].used==8:
            self.blocks.append(Block.create())
        b = self.blocks[-1]
        b.basis[b.used] = u
        b.factors[b.used] = v
        b.used += 1
        if self.arm=='ridge':
            k = np.vstack([u for u,v in self.arrays()])
            self.regularized = np.linalg.inv(k@k.T+.02*np.eye(len(k)))

    def size(self) -> int:
        return self.weights.nbytes+sum(b.size() for b in self.blocks)+(
            self.regularized.nbytes if self.regularized is not None else 0)


@dataclass
class Offer:
    action: int
    ask: int | None
    prediction: int | None


class Student:
    """One transient posterior and three persistent expandable readouts."""
    def __init__(self, arm: str = 'semantic'):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.channels = [Readout(arm) for _ in BANDS]
        self.state = State(32,arm=='queue')
        self.meter = Counter()
        self.pending = self.mass = self.active = None
        self.settled = True
        self.truth = 0.
        self.path = 0.

    def stored(self, X: np.ndarray) -> np.ndarray:
        """Read a batch [n,3,d] without consulting any temporary state."""
        return np.stack([m.scores(X[:,i,:]).argmax(-1)+BANDS[i]
                         for i,m in enumerate(self.channels)],axis=1)

    def begin(self, x: np.ndarray) -> None:
        if not self.settled or self.pending is not None:
            raise ValueError('Finish the current course first')
        if (x.shape!=(3,DIM) or not np.isfinite(x).all() or
                not np.allclose(np.linalg.norm(x,axis=1),1.,atol=1.e-6)):
            raise ValueError('Need three normalized continuous vectors')
        self.active = x.copy()
        inputs = [c.begin(key) for c,key in zip(self.channels,x)]
        a,b,c = [p for p,_ in inputs]
        self.predicted = [p for _,p in inputs]
        self.mass = a[:,None,None]*b[None,:,None]*c[None,None,:]
        self.q = choice(self.mass)
        self.n = self.t = 0
        self.evidence = 0.
        self.settled = self.accepted = False
        self.meter['open'] += 1

    def open_game(self) -> None:
        if self.pending is not None or self.active is None:
            raise ValueError('No course or pending decision')
        self.state.start()

    def push(self, point: int) -> None:
        if self.state.filled==32:
            self.state.filled = 31
        self.state.observe(point)

    def act(self, menus: list[tuple[int,int]]) -> Offer:
        if self.pending is not None or not menus or self.active is None:
            raise ValueError('Invalid or pending decision')
        votes = self.state.votes(menus[0])
        action = decode(votes,self.q)
        self.meter['action'] += 1
        if self.settled:
            self.pending = (None,None)
            return Offer(action,None,None)
        values = []
        for j,p in enumerate(menus):
            v = votes if not j else self.state.votes(p)
            answer = outputs(v)
            p1 = float(self.mass[answer].sum())
            values.append((min(p1,1.-p1),v,answer))
        j = max(range(len(values)),key=lambda n:values[n][0])
        minority,vote,answers = values[j]
        self.meter['menus'] += len(menus)
        self.t += 1
        # The ask decision is made before seeing any label. Never rely on
        # an absolute uncertainty threshold to escape from high confidence.
        floor = min(.04,.10*(1.-float(self.mass.max())))
        if self.n>=8 and minority<floor and self.t-self.n<=10:
            self.pending = (None,None)
            return Offer(action,None,None)
        guess = decode(vote,self.q)
        self.pending = (answers,guess)
        return Offer(action,j,guess)

    def receipt(self, correct: bool | None) -> None:
        if self.pending is None:
            raise ValueError('No action')
        answers,guess = self.pending
        if correct is not None and (answers is None or type(correct) is not bool):
            raise ValueError('Invalid verdict')
        self.pending = None
        if correct is None:
            return
        ok = answers if (guess==correct) else ~answers
        p = float(self.mass[ok].sum())
        z = .06+.88*p
        self.evidence += math.log(2*z)
        self.path += .88*p*(1.-p)/z
        self.mass *= (.06+.88*ok)/z
        self.n += 1
        self.meter['paid'] += 1
        self.q = choice(self.mass)
        if self.mass.max()>=.995 and self.evidence>=math.log(256.):
            self._promote()
        elif self.n>=LIMIT:
            self.finish()

    def _promote(self) -> None:
        labels = np.asarray(self.q)-OFF
        proposals = [c.propose(x,y) for c,x,y in zip(self.channels,self.active,labels)]
        if any(p is None for p in proposals):
            self.meter['incompatible'] += 1
            self.finish()
            return
        for c,update,probs,y in zip(self.channels,proposals,self.predicted,labels):
            c.commit(update,probs,y)
        self.accepted = self.settled = True
        self.meter['accepted'] += 1
        self.mass = None
        self.q = tuple(map(int,self.stored(self.active[None,:])[0]))

    def finish(self) -> None:
        """Dropping an unqualified candidate does not change persistent behavior."""
        if self.pending is not None:
            raise ValueError('Cannot switch during a decision')
        if not self.settled:
            self.meter['freeze'] += 1
            self.settled = True
            self.mass = None
            self.q = tuple(map(int,self.stored(self.active[None,:])[0]))

    def size(self) -> int:
        return sum(c.size() for c in self.channels)+(0 if self.mass is None else self.mass.nbytes)
