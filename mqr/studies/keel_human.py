"""E16. Selection from prior uncertainty alone, with separate learning and deployment."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.harbor_natural import checked


class GainRing:
    """Per-user [N,8] history. Orthogonal cyclic shift followed by replacement."""
    def __init__(self, n: int):
        self.values = np.zeros((n,8))
        self.total = np.zeros(n)
        self.count = 0

    def average(self, all_history: bool = False) -> np.ndarray:
        if all_history:
            return self.total/max(self.count,1)
        return self.values.sum(1)/max(min(self.count,8),1)

    def push(self, value: np.ndarray) -> None:
        checked(value.shape == self.total.shape and np.isfinite(value).all(), 'gain history')
        self.values = np.roll(self.values,1,axis=1)
        self.values[:,0] = value
        self.total += value
        self.count += 1


class Selector:
    """No labels or estimates of ratings. Exactly one request per completed active pair."""
    def __init__(self, n: int):
        self.ring = GainRing(n)
        self.reserve = np.zeros(n,bool)
        self.cash = np.zeros(n)
        self.tick = 0

    def choose(self, gain: np.ndarray, ratio: np.ndarray, policy: str,
               override: np.ndarray | None) -> np.ndarray:
        if policy == 'replay':
            checked(override is not None and override.shape == self.cash.shape and
                    override.dtype.kind == 'b', 'external purchase mask')
            answer = override.copy()
        elif policy in ('active','lifetime','first','uniform'):
            if self.tick%2:
                answer = self.reserve.copy()
            else:
                answer = gain >= self.ring.average(policy=='lifetime')
                if policy in ('first','uniform'):
                    answer[:] = policy=='first'
                self.reserve = ~answer
        elif policy=='decay':
            self.cash += np.sqrt(ratio.clip(0.,1.))
            answer = self.cash>=1.
            self.cash -= answer
        elif policy in ('full','frozen'):
            answer = np.full(len(self.cash),policy=='full',bool)
        else:
            raise ValueError('Unknown acquisition policy')
        self.ring.push(gain)
        if policy!='replay':
            self.tick += 1
        return answer


@dataclass(frozen=True)
class LowerBound:
    """Reference parameters and margin constraints at earlier paid movie features."""
    start: np.ndarray
    x: np.ndarray
    base: np.ndarray
    side: np.ndarray
    gap: np.ndarray
    selected: np.ndarray

    @classmethod
    def register(cls, mean: np.ndarray, x: np.ndarray, prior: np.ndarray) -> LowerBound:
        gap = prior+np.einsum('nd,nkd->nk',mean,x)-.5
        return cls(mean.copy(),x.copy(),prior.copy(),np.sign(gap),np.abs(gap),np.abs(gap)>=.05)

    def margin(self, proposal: np.ndarray) -> np.ndarray:
        return self.side*(self.base+np.einsum('nd,nkd->nk',proposal,self.x)-.5)

    def apply(self, proposal: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        gap = self.margin(proposal)
        bind = self.selected & (gap<.025)
        alpha = np.divide(self.gap-.025,self.gap-gap,where=bind,
                          out=np.ones_like(gap)).min(1)
        checked(np.all((alpha>=0.) & (alpha<=1.)), 'margin factor')
        return self.start + alpha[:,None]*(proposal-self.start),alpha


class Personalized:
    """Filter [N,D+1] means and [N,D+1,D+1] covariance with a decaying final coordinate."""
    def __init__(self, n: int, variances: np.ndarray, moment: np.ndarray):
        d = len(variances)
        checked(variances.min()>=0. and moment.shape==(d,d), 'prior')
        self.prior = variances
        self.moment = moment
        self.selector = Selector(n)
        self.mean = np.zeros((n,d))
        self.live = self.mean[:,:-1].copy()
        self.cov = np.tile(np.diag(variances),(n,1,1))
        self.clock = np.full(n,-1,dtype=np.int64)
        self.anchors = None
        self.pending = None

    def request(self, x: np.ndarray, time: np.ndarray, prior: np.ndarray, policy: str,
                override: np.ndarray | None = None) -> np.ndarray:
        """Observe the next visible features. No label-dependent quantity affects selection."""
        checked(self.pending is None and self.live.shape==x.shape and (time>=self.clock).all()
                and self.clock.shape==time.shape==prior.shape, 'request order')
        rho = np.exp(-(time-self.clock)/120.)
        self.clock[:] = time
        self.mean[:,-1] *= rho
        self.cov[:,:,-1] *= rho[:,None]
        self.cov[:,-1,:] *= rho[:,None]
        self.cov[:,-1,-1] += self.prior[-1]*(1-rho**2)
        z = np.column_stack((x,np.ones(len(x))))
        v = np.einsum('nij,nj->ni',self.cov,z)
        scale = (1.+(v*z).sum(1))[:,None]
        utility = ((v@self.moment)*v).sum(1)/scale[:,0]
        static = np.einsum('ni,nij,nj->n',x,self.cov[:,:-1,:-1],x)
        ratio = static/((x*x)@self.prior[:-1])
        checked(np.all((ratio>=-1.e-9)&(ratio<=1.+1.e-9)), 'posterior variance ratio')
        chosen = self.selector.choose(utility,ratio,policy,override)
        self.pending = (chosen.copy(),v/scale,v,z,prior.copy())
        return chosen

    def settle(self, paid: np.ndarray, protected: bool = True) -> dict:
        """Consume a dense vector with one entry per approved request and no other labels."""
        checked(self.pending is not None,'pending verdict')
        take,g,v,z,prior = self.pending
        checked(paid.shape==(int(take.sum()),) and np.isin(paid,[0.,1.]).all(),'paid only')
        residual = np.zeros(len(g))
        residual[take] = paid-prior[take]-(z[take]*self.mean[take]).sum(1)
        delta = g*residual[:,None]
        self.mean += delta
        self.cov -= (g*take[:,None])[:,:,None]*v[:,None,:]
        shadow = self.mean[:,:-1]
        live = shadow
        alpha = np.ones(len(take))
        checks = violations = 0
        if self.anchors is not None:
            if protected:
                live,alpha = self.anchors.apply(shadow)
            margins = self.anchors.margin(live)
            measured = self.anchors.selected & take[:,None]
            checks = int(measured.sum())
            violations = int((measured & (margins<.025-1.e-11)).sum())
            checked(not protected or violations==0,'margin failure')
        distance = np.linalg.norm(live-self.live,axis=1)
        self.live[:] = live
        self.pending = None
        return dict(asked=int(take.sum()),moved=int((distance>1.e-12).sum()),
                    shadow_norm=float(np.linalg.norm(delta,axis=1).sum()),
                    online_norm=float(distance.sum()),limited=int((take&(alpha<1.)).sum()),
                    checks=checks,violations=violations)

    def predict(self, x: np.ndarray, time: np.ndarray, prior: np.ndarray,
                old: bool = False) -> np.ndarray:
        """Strictly future service forecasts or time-independent long-term review."""
        checked(self.pending is None,'no pending release')
        scores = prior+np.einsum('nkd,nd->nk',x,self.live)
        if not old:
            dt = time-self.clock[:,None]
            checked((dt>0).all(),'future forecast')
            scores += self.mean[:,-1:]*np.exp(-dt/120.)
        return scores.clip(0.,1.)

    def nbytes(self) -> int:
        """Retained numeric arrays per user, excluding shared features and model."""
        fields = [self.live,self.mean,self.cov,self.clock,self.selector.cash,self.selector.reserve,
                  self.selector.ring.values,self.selector.ring.total]
        if self.anchors is not None:
            fields += list(vars(self.anchors).values())
        return sum(x.nbytes for x in fields)//len(self.mean)

