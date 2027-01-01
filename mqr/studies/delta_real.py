"""E20. Cross-threshold residual state, signed ring transport and protected snapshots."""
from __future__ import annotations

import numpy as np

from mqr.studies.harbor_natural import checked


CODES = .5*np.array([[1.,1.,1.,1.], [1.,-1.,1.,-1.], [1.,1.,-1.,-1.]])


def slots(n: int) -> list[int]:
    """Uniform precommitted positions within six offers, independent of outcomes."""
    checked(type(n) is int and 0 <= n <= 6, 'bad allowance')
    return np.flatnonzero(np.diff(np.arange(7)*n//6)).tolist()


def rotate(x: np.ndarray, step: int, axis: int = -1) -> np.ndarray:
    """Apply Q**step along one axis; Q e[d-1] = -e[0]."""
    width = x.shape[axis]
    turns, step = divmod(step, width)
    z = np.roll(x, step, axis=axis)
    if turns%2:
        z *= -1
    region = [slice(None)]*x.ndim
    region[axis] = slice(step)
    z[tuple(region)] *= -1
    return z


def predict(key: np.ndarray, x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """One threshold per user; key [n,d], features [n,t,d] and base [n,t]."""
    z = np.einsum('ntd,nd->nt', x, key)
    return (base + np.sqrt(base*(1.-base))*z).clip(0., 1.)


class Learner:
    """Batch of independent students with a Gaussian residual working model."""
    def __init__(self, users: int, width: int, bias: float, spread: float,
                 rotate_state: bool = True, project: bool = True):
        checked(users > 0 and width > 0 and bias > 0 and spread >= 0., 'bad prior')
        self.prior = np.diag(np.r_[bias, np.full(width-1, spread)])
        self.cov = np.broadcast_to(self.prior,(users,width,width)).copy()
        self.mean = np.zeros((users,width))
        self.matrix = np.zeros((users,4,width))
        self.labels = np.zeros((users,3),dtype=bool)
        self.live = None
        self.phase = 0
        self.paid = 0
        self.active = self.distance = self.drift = 0.
        self.ring = rotate_state
        self.project = project

    def export(self) -> np.ndarray:
        return rotate(self.mean, -self.phase)

    def read(self, task: np.ndarray) -> np.ndarray:
        checked(task.shape == (len(self.mean),) and task.dtype.kind in 'iu' and
                np.all((task>=0) & (task<3)), 'task lookup')
        checked(self.labels[np.arange(len(task)), task].all(), 'unregistered')
        return np.einsum('ni,nij->nj', CODES[task], self.matrix)

    def _write(self) -> None:
        if not self.project:
            return
        x = CODES[self.live]
        before = np.einsum('ki,nij->nkj', CODES, self.matrix)
        after = self.export()
        error = after-self.read(self.live)
        proposal = self.matrix + x[:,:,None]*error[:,None,:]
        outputs = np.einsum('ki,nij->nkj', CODES, proposal)
        before[np.arange(len(x)), self.live] = after
        drift = float(abs(outputs-before).max())
        checked(drift<1.e-11, 'readout projection')
        self.drift = max(self.drift, drift)
        self.matrix = proposal

    def begin(self, task: np.ndarray, transfer: float, mean_only: bool = False) -> None:
        """Initialize an unseen query route and keep all previously registered responses."""
        n = len(self.mean)
        checked(0 <= transfer <= 1 and task.shape == (n,) and task.dtype.kind in 'iu'
                and ((task>=0)&(task<3)).all(), 'task key')
        checked(not self.labels[np.arange(n),task].any(), 'already learned')
        self.mean = self.export()*transfer
        saved = rotate(rotate(self.cov, -self.phase, 1), -self.phase, 2)
        scale = 0. if mean_only else transfer**2
        self.cov = scale*saved+(1.-scale)*self.prior
        self.live = task.copy()
        self.phase = 0
        self.labels[np.arange(n),task] = True
        self._write()

    def pay(self, x: np.ndarray, base: np.ndarray, bit: np.ndarray) -> None:
        """Consume exactly one paid bit per user [n] and the corresponding rows [n,d]."""
        n = len(self.mean)
        checked(self.live is not None and x.shape == self.mean.shape and
                base.shape == bit.shape == (n,) and np.isfinite(x).all() and
                ((base>0)&(base<1)).all() and np.isin(bit,(0,1)).all(), 'receipt')
        if self.ring:
            self.phase += 1
            self.mean = rotate(self.mean,1)
            self.cov = rotate(rotate(self.cov,1,1),1,2)
            x = rotate(x,self.phase)
        v = np.einsum('nij,nj->ni', self.cov, x)
        gain = v/(1.+np.sum(v*x,axis=1,keepdims=True))
        y = (bit-base)/np.sqrt(base*(1.-base))
        step = gain*(y-np.sum(x*self.mean,axis=1))[:,None]
        self.mean += step
        self.cov -= gain[:,:,None]*v[:,None,:]
        self._write()
        norms = np.linalg.norm(step,axis=1)
        self.distance += float(norms.sum())
        self.active += int(np.count_nonzero(norms>1.e-12))
        self.paid += n

    def payload(self) -> int:
        """Per-user arrays only, excludes the common prior and class codes."""
        return (self.cov[0].nbytes+self.mean[0].nbytes+self.matrix[0].nbytes+
                self.labels[0].nbytes+(0 if self.live is None else self.live.itemsize))

