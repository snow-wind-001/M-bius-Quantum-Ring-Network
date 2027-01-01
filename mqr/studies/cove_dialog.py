"""E36. Orthogonal two-slot memory and a constrained streaming calibration head."""
from __future__ import annotations

import numpy as np


def features(scores: np.ndarray, cue: np.ndarray, mode: str = 'main') -> np.ndarray:
    """From [batch, 3] normalized margins and a [batch] cue to [batch,6] design."""
    if scores.ndim!=2 or scores.shape[1]!=3 or cue.shape!=(len(scores),):
        raise ValueError('Expected a score triple and one cue per item')
    if not (np.isfinite(scores).all() and np.isfinite(cue).all()):
        raise ValueError('Nonfinite features')
    # First write the agent, then rotate and write the user. No cross-dialogue state.
    h = np.zeros((len(scores),2))
    j = np.array([[0.,-1.],[1.,0.]])
    for t in range(2):
        h = h@j.T
        h[:,0] += scores[:,t]
    u,a = h.T
    x = np.column_stack((np.ones(len(u)),a,u,scores[:,2],a*u,cue))
    if mode=='nocue':
        x[:,5] = 0.
    if mode=='linear':
        x[:,4:] = 0.
    if mode=='noagent':
        # Prevent indirect context access through the joint question and the product.
        x[:,[1,3,4]] = 0.
    return x


def givens(r: np.ndarray, x: np.ndarray) -> None:
    """Append [d] row x to a [d,d] triangular factor. In-place R'ᵀR'=RᵀR+xxᵀ."""
    z = x.copy()
    for i in range(len(z)):
        a,b = r[i,i],z[i]
        radius = np.hypot(a,b)
        if radius<=0.:
            raise ValueError('Positive initial precision required')
        c,s = a/radius,b/radius
        p,q = r[i,i:].copy(),z[i:].copy()
        r[i,i:] = c*p+s*q
        z[i:] = -s*p+c*q
        z[i] = 0.


class Calibrator:
    """Streaming least squares with a shared six-parameter head and margin constraints.

    The caller sees only a [6] contrast at decision time. The one-bit accept/supply
    label enters once and only if the update was purchased.
    """

    def __init__(self, mode: str = 'main') -> None:
        self.mode = mode
        self.w = np.array([0.,1/3,1/3,1/3,0.,0.])
        if mode=='noagent':
            self.w[1:4] = [0.,1.,0.]
        self.b = 2*self.w.copy()
        self.direct = mode=='direct'
        self.r = (2. if self.direct else np.sqrt(2.))*np.eye(6)
        self.constraints = []
        self.queue = []
        self.pending = None
        self.n = 0

    def solve(self, x: np.ndarray) -> np.ndarray:
        """Return inverse precision times [6]. Use direct elimination for the control."""
        if self.direct:
            return np.linalg.solve(self.r,x)
        return np.linalg.solve(self.r,np.linalg.solve(self.r.T,x))

    @property
    def payload(self) -> int:
        """Estimate persistent float64 payload including replay and pending query."""
        size = self.w.nbytes+self.r.nbytes+self.b.nbytes
        size += sum(x.nbytes+8 for x,_ in self.constraints)
        size += sum(x.nbytes for x in self.queue)
        return size+(self.pending.nbytes if self.pending is not None else 0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.where(x@self.w>0.,1,-1)

    def decide(self, x: np.ndarray, force: bool | None = None) -> tuple[int,bool]:
        """Commit before label access. If skipped, the stream moves to the next input."""
        if self.pending is not None:
            raise RuntimeError('Pending receipt')
        if x.shape!=(6,) or not np.isfinite(x).all():
            raise ValueError('Invalid design')
        ask = self.mode in ('full','reset_full') or abs(x@self.w)<.35 or x@self.solve(x)>.45
        ask = bool(ask if force is None else force)
        if ask:
            self.pending = x.copy()
        return int(self.predict(x)),ask

    def update(self, y: int) -> dict:
        """Fit using all paid labels so far, then clip the move on the feasible segment."""
        if self.pending is None or y not in (-1,1):
            raise ValueError('Expected a purchased signed label')
        x = self.pending
        self.pending = None
        self.n += 1
        if self.direct:
            self.r += np.outer(x,x)
        else:
            givens(self.r,x)
        self.b += y*x
        d = self.solve(self.b)-self.w
        alpha = 1.
        for z,margin in self.constraints:
            if z@d<0.:
                alpha = min(alpha,max(0.,float((z@self.w-margin)/(-z@d))))
        constrained = alpha<1.
        if constrained:
            alpha *= .95
        self.w += alpha*d
        slack = min((z@self.w-m for z,m in self.constraints),default=0.)
        if slack < -1e-10:
            raise ArithmeticError('Anchor violation')
        if self.mode!='unprotected':
            self.queue.append(y*x)
        return dict(step=float(np.linalg.norm(alpha*d)),limited=constrained,scale=alpha,slack=float(slack))

    def seal(self) -> None:
        """One minimum positive margin of a paid response becomes the next constraint."""
        if self.pending is not None:
            raise RuntimeError('Pending query')
        correct = [z for z in self.queue if z@self.w>0.]
        if correct:
            z = min(correct,key=lambda r:r@self.w)
            self.constraints.append((z,.5*float(z@self.w)))
        self.queue.clear()
