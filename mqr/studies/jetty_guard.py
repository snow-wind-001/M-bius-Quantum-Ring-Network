"""E15. A metric over paid skill contrasts and finite-step margin constraints."""
from __future__ import annotations

import numpy as np

from mqr.studies.buoy_query import Reader
from mqr.studies.tide_exclude import probability


def transform(rows: np.ndarray, memory: list[np.ndarray]) -> np.ndarray:
    """Apply (I + 4 U.T U)^-1 to each [n,d] row. No d by d matrix."""
    if not memory:
        return rows.copy()
    u = np.stack(memory)
    return rows - np.linalg.solve(u @ u.T + .25*np.eye(len(u)), u @ rows.T).T @ u


def project(g: np.ndarray, memory: list[np.ndarray], rows: list[np.ndarray],
            slack: np.ndarray, equality: bool = False) -> tuple[np.ndarray, dict]:
    """Project a capped step with A delta >= -slack, or A delta = 0 for equality."""
    if slack.shape != (len(rows),) or not np.isfinite(slack).all() or slack.min(initial=0.) < -1.e-9:
        raise ValueError('Current point must be feasible')
    norm = np.linalg.norm(g)
    cap = min(2.*norm, 1.)
    delta = np.zeros_like(g)
    stats = dict(cap=float(cap), changed=False, conflict=False, blocked=False, sweeps=0,
                 cosine=1., clipped=False, violation=0.)
    if norm < 1.e-10:
        return delta, stats
    v = transform(g[None],memory)[0]
    v *= cap/np.linalg.norm(v)
    stats['cosine'] = float(g @ v / (norm*cap))
    if not rows:
        return v, stats
    a = np.stack(rows)
    raw = a @ v
    stats['violation'] = float(np.maximum(0.,-raw-slack).max())
    stats['conflict'] = stats['violation'] > 1.e-11
    if not equality and not stats['conflict']:
        return v, stats
    h = transform(a,memory)
    gram = a @ h.T
    if equality:
        dual = np.linalg.lstsq(gram,-raw,rcond=1.e-12)[0]
    else:
        # Dual coordinate descent. Duplicates need no special treatment.
        dual = np.zeros(len(rows))
        offset = raw + slack
        for count in range(1,4097):
            for i, row in enumerate(gram):
                dual[i] = max(0.,dual[i] - (row @ dual + offset[i])/row[i])
            residual = gram @ dual + offset
            if np.max(np.abs(np.minimum(dual,residual))) < 1.e-11:
                break
        else:
            stats.update(blocked=True, sweeps=count, changed=True)
            return delta, stats
        stats['sweeps'] = count
    delta = v + dual @ h
    size = np.linalg.norm(delta)
    if size > cap:
        delta *= cap/size
        stats['clipped'] = True
    stats['changed'] = bool(np.linalg.norm(delta-v)>1.e-10)
    drift = np.abs(a @ delta) if equality else -a @ delta - slack
    if not np.isfinite(delta).all() or np.max(drift) > 1.e-9 or delta @ g < -1.e-9:
        stats['blocked'] = True
        return np.zeros_like(delta), stats
    return delta, stats


class SkillGuard(Reader):
    """Single-verdict readout. Memory uses candidate contrasts, never task IDs."""

    def __init__(self, metric: str = 'conflict', policy: str = 'margin',
                 *, replay: bool = False):
        super().__init__('free')
        if metric not in ('none','gradient','all','conflict','aligned'):
            raise ValueError('Unknown metric')
        if policy not in ('margin','equal','free'):
            raise ValueError('Unknown policy')
        self.metric, self.policy, self.replay = metric, policy, replay

    def select(self, g: np.ndarray) -> list[np.ndarray]:
        """Match signed old skill directions against the current [d] gradient."""
        if self.metric in ('conflict','aligned'):
            sign = -1 if self.metric=='conflict' else 1
            return [u for u in self.memory if sign*(u @ g)>0.]
        return self.memory

    def settle(self, correct: bool, *, admit: bool | None = None) -> dict:
        """Update after one paid Boolean. Explicit timing is restricted to replay."""
        if self.pending is None or type(correct) is not bool:
            raise ValueError('One committed Boolean verdict required')
        if (self.replay and type(admit) is not bool) or (not self.replay and admit is not None):
            raise ValueError('Replay needs a fixed clock. Online mode forbids it.')
        x,scores,seen,pick = self.pending
        ok = seen == (seen[pick] if correct else -seen[pick])
        g = (probability(scores+np.log(19.)*ok)-probability(scores)) @ x
        active = self.select(g)
        old = np.array([a @ self.w for a in self.anchors])
        floor = np.asarray(self.values)*(.5 if self.policy=='margin' else 1.)
        step, info = project(g,active,self.anchors,old-floor,self.policy=='equal')
        new = self.w + step
        gaps = np.array([a @ new for a in self.anchors])
        drift = (np.abs(gaps-floor) if self.policy=='equal' else floor-gaps).max(initial=0.)
        if drift > 1.e-8 or not np.isfinite(new).all():
            raise ArithmeticError('Nonfinite or infeasible point')
        self.w = new
        unique = ok.sum()==1 and len(x)>1
        sample = None
        if self.metric=='gradient':
            sample = g
        elif unique and self.metric!='none':
            sample = x[ok][0]-x[~ok].mean(0)
        if sample is not None and np.linalg.norm(sample)>1.e-10:
            self.memory = (self.memory+[sample/np.linalg.norm(sample)])[-16:]
        if not self.replay:
            admit = self.clock//8 != self.block and correct and unique
        enrolled = False
        if admit and len(x)>1:
            top = int((x @ self.w).argmax())
            rows = x[top]-np.delete(x,top,axis=0)
            margins = rows @ self.w
            if margins.min()>1.e-6:
                self.block = self.clock//8
                enrolled = True
                # Unprotected controls only log which questions would qualify.
                if self.policy!='free':
                    self.anchors.extend(rows)
                    self.values.extend(margins.tolist())
        self.clock += 1
        self.pending = None
        return dict(**info,step=float(np.linalg.norm(step)),drift=float(drift),
                    slope=float(step @ g),enrolled=enrolled,active=len(active),
                    unique=bool(unique))
