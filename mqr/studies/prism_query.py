"""One binary lesson may ask about another pair on the same board instead of the action."""
from __future__ import annotations

from math import erfc, pi, sqrt

import numpy as np

from mqr.studies.loom_filter import D, unit


def gain(models: list, weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Expected trace reduction in a [components,12] Gaussian mixture for [pairs,12] queries."""
    if (x.ndim != 2 or x.shape[1] != D or not np.isfinite(x).all() or
            weights.shape != (len(models),) or np.any(weights < 0) or abs(weights.sum()-1.)>1.e-10):
        raise ValueError('Invalid queries or weights')
    x = x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-14)
    mu = np.stack([p.m for p in models])
    root = np.stack([p.L for p in models])
    noise = np.array([p.noise**2 for p in models])[:,None]
    a = x @ root
    sd = np.sqrt((a*a).sum(2)+noise)
    z = (mu@x.T)/sd
    phi = np.exp(-.5*z*z)/sqrt(2*pi)
    prob = np.array([.5*erfc(-t/sqrt(2.)) for t in z.ravel()]).reshape(z.shape)
    p = weights@prob
    cross = (prob*weights[:,None]).T @ (mu-weights@mu)
    cross += ((weights[:,None]*phi/sd)[:,:,None]*(a @ root.transpose(0,2,1))).sum(0)
    return (cross*cross).sum(1)/np.maximum(p*(1.-p),1.e-12)


def choose(student, deltas: np.ndarray, *, cold: bool = False) -> int:
    """Pick one comparison without receiving either an action label or a test score."""
    if student.pending is None or not student.pending[2] or student.live is None:
        raise ValueError('A paid request must already be pending')
    if cold:
        values = gain([student.live[0]],np.ones(1),deltas)
    else:
        values = gain(student.live,student.posterior,deltas)
    return int(values.argmax())


def redirect(student, delta: np.ndarray) -> None:
    """The new receipt asks whether point two is preferable. Do not alter the deployed move."""
    if student.pending is None or not student.pending[2]:
        raise ValueError('No purchased request')
    if delta.shape!=(D,) or not np.isfinite(delta).all():
        raise ValueError('Expected finite second minus first vector')
    x = unit(delta)
    z = [p.decide(x) for p in student.live]
    p = np.clip([.5*erfc((1-2*c)*v/sqrt(2.)) for c,v in z],.002,.998)
    if len(student.live) != 5:
        raise ValueError('Expected five experts')
    student.pending = 1, x, True, p
