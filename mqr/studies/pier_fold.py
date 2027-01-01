"""Constrain a posterior point cloud with at most 32 signed comparisons of the current lesson."""
from __future__ import annotations

import numpy as np

from mqr.studies.loom_filter import D,unit
from mqr.studies.pier_student import Pier
from mqr.studies.quay_student import Belief


def sigma(b: Belief) -> tuple[np.ndarray,np.ndarray]:
    """[components*24,12] paired sigma points. Each component has matching first two moments."""
    root = np.linalg.cholesky(b.cov).transpose(0,2,1)*np.sqrt(D)
    samples = b.m[:,None,:]+np.concatenate((root,-root),axis=1)
    return samples.reshape(-1,D),np.repeat(b.pi/(2*D),2*D)


def correct(samples: np.ndarray, weights: np.ndarray, normals: np.ndarray, reflect: bool) -> tuple:
    """Four rounds on [points,12] by [payments,12] unit normals. No access to teacher parameters."""
    points = samples.copy()
    visits = 0
    for k in range(5):
        signed = points@normals.T
        idx = signed.argmin(1)
        worst = signed[np.arange(len(points)),idx]
        broken = worst < -1.e-12
        mass = float(weights @ broken)
        if k==0:
            first = mass
        if k==4 or not broken.any():
            break
        h = (2. if reflect else 1.)*np.minimum(worst,-0.)*broken
        points -= h[:,None]*normals[idx]
        visits += int(broken.sum())
    return points,first,mass,visits


class Fold(Pier):
    """Shadow points reinitialize after each purchase. Only the compressed readout acts."""

    def __init__(self, channels, addresses: dict, name: str):
        if name not in ('fold','center','project','cold_fold'):
            raise ValueError('Unknown constraint method')
        super().__init__(channels,addresses,'cold' if name=='cold_fold' else 'aim')
        self.method = name
        self.known = np.zeros((32,D))
        self.query = None
        # Per-step diagnostics for an external evaluator. The policy does not read this list.
        self.log = []

    def seal(self) -> None:
        super().seal()
        self.known.fill(0.)
        self.query = None

    def propose(self, delta: np.ndarray, *, force: bool = False) -> tuple:
        result = super().propose(delta,force=force)
        self.query = unit(delta) if result[1] else None
        return result

    def select(self, contrasts: np.ndarray, seed: int) -> int:
        j = super().select(contrasts,seed)
        self.query = unit(contrasts[j])
        return j

    def settle(self, second: bool | None) -> float:
        if second is not None and self.belief is not None and self.belief.n>=len(self.known):
            raise ValueError('Comparison memory full')
        before = self.w
        super().settle(second)
        if second is None:
            self.query = None
            return 0.
        b = self.belief
        self.known[b.n-1] = (1 if second else -1)*self.query
        self.query = None
        if self.method=='center':
            samples = (b.pi@b.m)[None,:]
            weights = np.ones(1)
        else:
            samples,weights = sigma(b)
        fixed,initial,remain,visits = correct(samples,weights,self.known[:b.n],self.method!='project')
        start,end = weights@samples,weights@fixed
        diff = ((fixed**2).sum(1)-(samples**2).sum(1))
        self.stage = self.memory.preview(unit(end))
        self.log.append((initial,remain,visits,float(weights@diff),float(np.max(abs(diff))),
                         float(np.linalg.norm(self.w-self.stage.value)),start,end))
        self.w = self.stage.value
        return float(np.linalg.norm(self.w-before))
