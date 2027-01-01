"""Online update for a persistent three-valued rule and a new hidden sign per lesson."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_engine import L, R, require
from mqr.studies.cove_student import BASIS, Q
from mqr.studies.strait41_alias import UNIFORM

ARMS = ('bank','solo','five')


def probability(delta: np.ndarray) -> np.ndarray:
    """[... ,3] estimated score gaps -> six probabilities of preferring the second point."""
    q = .5+.47*np.tanh(6.*delta)
    return np.concatenate((q,1.-q),axis=-1)


def gain(gaps: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Expected reduction in entropy of the joint hypothesis under the working model."""
    q = probability(gaps)
    def entropy(x):
        return -x*np.log(x)-(1.-x)*np.log(1.-x)
    return np.maximum(0.,entropy(q@p)-entropy(q)@p)


def conditional(post: np.ndarray) -> np.ndarray:
    """Signed expectation by meaning, with zero evidence in an unsupported class."""
    return np.divide(post[:3]-post[3:],post[:3]+post[3:],out=np.zeros(3),
                     where=post[:3]+post[3:]>1.e-12)


def readout(packet: np.ndarray, q: np.ndarray, method: str='safe') -> tuple:
    """Signed conditional recall for one sealed posterior and one shared 3-vector."""
    post, normal, margin = packet[:6],packet[6:9],float(packet[9])
    base = post[:3]-post[3:]
    drift = q*conditional(post)-base
    share = .5
    delta = float(normal@drift)
    if method=='fixed':
        share = 0.
    elif method=='safe':
        if margin>1.e-9 and delta < -.5*margin:
            share = -.25*margin/delta
    elif method!='half':
        raise ValueError('unknown recall policy')
    return base+share*drift,share


class Student:
    """Three reusable probabilities per name, ten values per archived behavior, six per ring."""

    def __init__(self, policy: str='bank', direct: bool=False):
        require(policy in ARMS,'policy')
        self.policy = policy
        self.direct = direct
        self.shared = {}
        self.aliases = []
        self.blocks = []
        self.active = None
        self.peak = 0
        self.checked = self.clips = self.reversed = 0
        self.minimum = 1.

    @property
    def p(self) -> np.ndarray:
        return self.post[:3]-self.post[3:]

    def read(self, idx: int) -> np.ndarray:
        if not 0<=idx<len(self.aliases):
            raise IndexError(idx)
        b,j = divmod(idx,6)
        if self.direct:
            return self.blocks[b][j].copy()
        return BASIS[min(6,len(self.aliases)-6*b)-1-j] @ self.blocks[b]

    def recall(self, idx: int, method: str='safe') -> np.ndarray:
        packet = self.read(idx)
        if self.policy=='solo':
            method = 'fixed'
        return readout(packet,self.shared[self.aliases[idx]],method)[0]

    def verify(self) -> None:
        for j,key in enumerate(self.aliases):
            row = self.read(j)
            if row[9]<=1.e-9:
                continue
            q = self.shared[key]
            method = 'fixed' if self.policy=='solo' else 'safe'
            w,share = readout(row,q,method)
            ratio = float(w@row[6:9]/row[9])
            require(ratio>=.75-1.e-7,'old behavior')
            self.checked += 1
            self.minimum = min(self.minimum,ratio)
            self.clips += int(method=='safe' and share<.5-1.e-9)
            self.reversed += int(readout(row,q,'half')[0]@row[6:9]<-1.e-10)

    def begin(self, alias: str) -> None:
        require(self.active is None and isinstance(alias,str) and alias,'open lesson or empty name')
        self.active = alias
        self.count = 0
        self.cards = []
        if alias not in self.shared or self.policy=='solo':
            self.shared[alias] = UNIFORM.copy()
        prior = self.shared[alias]
        self.post = np.r_[prior,prior]*.5
        self.memory()
        self.verify()

    def choose(self, x: np.ndarray, pts: list, review: int | None=None) -> tuple:
        require(x.shape==(16,3) and np.isfinite(x).all() and len(set(pts))==len(pts)==16,'menu')
        if review is None:
            require(self.active is not None and self.count<16,'closed')
            scores = gain(x[R]-x[L],self.post)
            k = int(np.argmax(scores.round(10)))
            value = float(scores[k])
            buy = self.count<5 if self.policy=='five' else (
                self.count==0 or (value>=.065 and len(self.cards)<8))
            self.count += 1
            if not buy:
                k = 0
            w = self.p
        else:
            w,k,value,buy = self.recall(review),0,0.,False
        a,b = int(L[k]),int(R[k])
        gap = float((x[b]-x[a])@w)
        bit = int(gap>1.e-12 or (abs(gap)<=1.e-12 and pts[b]<pts[a]))
        return [a,b],bit,buy,value

    def update(self, delta: np.ndarray, answer: int) -> list:
        require(self.active is not None and delta.shape==(3,) and np.isfinite(delta).all()
                and type(answer) is int and answer in (0,1) and len(self.cards)<8,'bad receipt')
        z = (2*answer-1)*delta
        before = self.post
        r = before*probability(z)
        self.post = .997*r/r.sum()+.003/6
        self.shared[self.active] = self.post[:3]+self.post[3:]
        self.cards.append(z)
        require(abs(self.post.sum()-1.)<1.e-9 and self.post.min()>0.,'posterior')
        self.memory()
        self.verify()
        return [float(np.linalg.norm(self.post-before)),1.,0]

    def seal(self) -> None:
        require(self.active is not None and len(self.cards)>0,'unpaid lesson')
        good = [z for z in self.cards if z@self.p>2.e-9]
        a = min(good,key=lambda z:round(float(z@self.p),10)) if good else np.zeros(3)
        record = np.r_[self.post,a,a@self.p]
        k = len(self.aliases)%6
        if k==0:
            self.blocks.append(np.zeros((6,10)))
        if self.direct:
            self.blocks[-1][k] = record
        else:
            self.blocks[-1] = Q@self.blocks[-1]+np.outer(BASIS[0],record)
        self.aliases.append(self.active)
        self.memory()
        self.active = None
        del self.cards,self.post
        self.verify()

    def memory(self) -> int:
        arrays = [*self.blocks,*self.shared.values()]
        if self.active is not None:
            arrays.extend([*self.cards,self.post])
        amount = sum(a.nbytes for a in arrays)
        self.peak = max(self.peak,amount)
        return amount
