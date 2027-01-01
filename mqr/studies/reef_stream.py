"""Fixed-size numerical state for protected semantic corrections. Identity ledger is separate."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_agent import H, single
from mqr.studies.reef_compact import Compact, ShortReadout, WIDTH, RAW
from mqr.studies.reef_agent import Readout, base_scores, direction, geometry
from mqr.studies.reef_cost_compact import ask

D = RAW+1
ARMS = ('stream','half','plain','frozen','late_stream','queue','explicit','quadratic')


def shrink(cue: Cue) -> Cue:
    """Drop quadratic features, keeping all scalar probe evidence."""
    if cue.vector.shape!=(WIDTH,):
        raise ValueError('Expected the full contrast fingerprint')
    x = np.append(cue.vector[:RAW],cue.vector[-1])
    return Cue(x/np.linalg.norm(x),cue.options)


class Explicit(Readout):
    """Slow reference retaining protected anchors and individual private offsets."""

    def __init__(self):
        super().__init__('metric')
        self.keys = np.empty((0,D))
        self.shared = np.zeros((D,4))

    def prepare(self, x: np.ndarray, h: int) -> tuple:
        r = np.eye(4)[h]-self.prior-x @ self.shared
        z = direction(self.keys,x,geometry(self.keys,self.labels,'metric'),self.rho)
        coeff = r/(self.rho+x @ z)
        dw = np.outer(z,coeff)
        return x.copy(),h,self.prior.copy(),dw,np.vstack(
            (-self.keys @ dw/np.sqrt(self.rho),np.sqrt(self.rho)*coeff))


class Moments:
    """15-D shared model. Old private rows are reconstructed lazily from confirmed targets."""

    predict = Readout.predict

    def __init__(self, mode: str='metric'):
        if mode not in ('plain','metric','frozen'):
            raise ValueError(mode)
        self.mode = mode
        self.rho = .5
        self.shared = np.zeros((D,4))
        self.gram = np.zeros((D,D))
        self.sums = np.zeros((4,D))
        self.counts = np.zeros(4,dtype=np.int64)
        self.path = self.drift = self.last = 0.
        self.prior = None

    @property
    def labels(self) -> range:
        """Only the count is required here. The names and labels reside in the registry."""
        return range(int(self.counts.sum()))

    def size(self) -> int:
        return sum(v.nbytes for v in (self.shared,self.gram,self.sums,self.counts))

    def vector(self, x: np.ndarray) -> np.ndarray:
        if self.mode=='frozen':
            return np.zeros_like(x)
        m = np.eye(D)
        keep = self.counts>0
        if self.mode=='metric' and keep.sum()>1:
            mean = self.sums[keep]/self.counts[keep,None]
            rows = mean-mean.mean(0)
            u = rows/np.sqrt((rows**2).sum(1,keepdims=True)+.01)
            m += 8*u.T @ u
        return np.linalg.solve(np.eye(D)+m @ self.gram/self.rho,m @ x)

    def prepare(self, x: np.ndarray, h: int) -> tuple:
        if x.shape!=(D,) or self.prior is None or not 0<=h<4:
            raise ValueError('Invalid semantic update')
        z = self.vector(x)
        denom = self.rho+x @ z
        if not np.isfinite(denom) or denom<self.rho-1.e-9:
            raise ArithmeticError('Lost the positive private contribution')
        coeff = (np.eye(4)[h]-self.prior-x @ self.shared)/denom
        dw = np.outer(z,coeff)
        norm2 = (z @ z+z @ self.gram @ z/self.rho+self.rho)*(coeff @ coeff)
        res = self.prior+x @ (self.shared+dw)+self.rho*coeff-np.eye(4)[h]
        return x.copy(),h,dw,float(np.sqrt(norm2)),float(np.max(np.abs(res)))

    def commit(self, update: tuple) -> None:
        x,h,dw,step,res = update
        if not np.isfinite([step,res]).all() or res>1.e-8:
            raise ArithmeticError('Invalid correction')
        self.shared += dw
        self.sums[h] += x
        self.counts[h] += 1
        self.gram += np.outer(x,x)
        self.last = step
        self.path += step
        self.drift = max(self.drift,res)


class Stream(Compact):
    """Online semantic transfer. Only a singleton certificate licenses a hard memory."""

    def __init__(self, arm: str='stream'):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__('queue' if arm=='queue' else 'compact')
        self.policy_name = arm
        if arm!='quadratic':
            self.memory = Explicit() if arm=='explicit' else Moments(
                arm if arm in ('plain','frozen') else 'metric')

    def _key(self, cue: Cue) -> int | None:
        if isinstance(self.memory,Moments):
            return self.words.get(cue.vector.tobytes())
        return super()._key(cue)

    def begin(self, u: str, v: str, cue: Cue, fixed: int | None=None) -> None:
        if self.policy_name=='quadratic':
            super().begin(u,v,cue,fixed)
        else:
            if self.current or self.pending or not u or not v or u==v or fixed is not None:
                raise ValueError('Invalid course or unfinished lesson')
            if (cue.vector.shape!=(D,) or not np.isfinite(cue.vector).all() or
                    abs(np.linalg.norm(cue.vector)-1)>1e-6 or cue.options.shape!=(4,) or
                    not np.isclose(cue.options.sum(),1) or not np.all(cue.options>=0)):
                raise ValueError('Invalid compact cue')
            self.mask,self.prior,self.path,self.mix = self._proposal(u,v,cue)
            self.current = u,v,cue
            self.fixed = None
            self.paid = self.turn = 0
            self._rank()
            p = self.prior.reshape(4,8).sum(0)
            self.audit.append((self.support(u),bool(p.max()>.5),int(p.argmax())))
        self.initial = self.guess.best

    def offer(self, pair: tuple) -> tuple[int,bool]:
        a,buy = super().offer(pair)
        if self.policy_name=='half':
            return a,buy
        one = self.pending[0]
        n = self.mask.bit_count()
        dissent = self.mask ^ one if a else one
        d = dissent.bit_count()
        if d==0:
            pay = False
        elif self.turn>24:
            pay = True
        elif single(self.mask,H) is not None and self.audit[-1][1]:
            pay = ask(-3,self.turn,n,d,bool(self.mask & (1<<self.initial)))
        elif self.guess.confidence>=.5-1.e-12:
            # On a successful prediction try to eliminate multiple options at once.
            target = min(n-1,6) if self.guess.confidence>.75+1.e-12 else min(n-1,4)
            pay = d>=max(1,target-int(self.turn>12))
        else:
            # If no program dominates, split the uncertainty by probability mass.
            ids = [j for j in range(32) if self.mask & (1<<j)]
            p = sum(self.prior[j] for j in ids if dissent & (1<<j))/self.prior[ids].sum()
            pay = min(p,1-p)>=(.25 if self.turn<=12 else .14)-1.e-12
        self.pending = (one,a,bool(pay))
        return a,bool(pay)
