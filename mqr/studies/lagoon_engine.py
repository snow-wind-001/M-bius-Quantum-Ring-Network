"""Switching reliability over paid binary signals on a four-by-four command graph."""
from __future__ import annotations

import itertools

import numpy as np

from mqr.studies.inlet_engine import CODES, Student

# Fixing the first node to +1 removes the unidentifiable global sign.
BITS = np.column_stack((np.ones(128), 1.-2.*((np.arange(128)[:, None] >> np.arange(7)) & 1)))
RELATION = (BITS[:, :4, None]*BITS[:, None, 4:]).reshape(128, 16)
MODES = np.array(list(itertools.product((1., 0., -1.), repeat=3)))
ADDRESS = np.kron(CODES, np.array([[1., 1.], [1., -1.]])/np.sqrt(2.))
ARMS = ('switch', 'recent', 'tree', 'local', 'late')


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


class Register:
    """64 independent orthogonal directions for the posterior of a named command."""
    def __init__(self):
        self.seen = np.zeros(64, bool)
        self.bank = np.zeros(64)

    def read(self, key: int) -> float:
        require(0 <= key < self.seen.size and self.seen[key], 'missing command')
        return float(np.clip(.5+.5*(self.bank @ ADDRESS[key]), 0., 1.))

    def register(self, key: int, p: float) -> None:
        require(0 <= key < self.seen.size and not self.seen[key] and 0 <= p <= 1,
                'invalid snapshot')
        u = ADDRESS[key]
        self.bank += u*(2.*p-1.-(self.bank @ u))
        self.seen[key] = True


class Learner(Student):
    """Learner with an exact joint filter, discounted counts, fixed tree, or local table.

    Measurements are integrated once per command. Rows represent node conventions,
    columns represent simultaneous channel states. All arms see only paid receipts.
    """
    def __init__(self, arm: str, parameters: tuple, matching: bool = False):
        require(arm in ARMS, 'unknown arm')
        super().__init__('matched' if matching else 'table')
        self.arm = arm
        self.hazard, self.strength, self.decay = parameters
        require(all(0. <= v <= 1. for v in parameters), 'invalid parameters')
        self.archive = Register()
        self.q = np.full((128, 27 if arm in ('switch', 'late') else 1), 1.)
        self.q /= self.q.size
        self.count = np.zeros((3, 2))
        self.matching = matching

    def begin_task(self, edge: int, room: int) -> float:
        """Only an observable edge and its channel enter. 3 denotes initial calibration."""
        require(0 <= room <= 3 and 0 <= edge < 16 and self.key is None, 'command ordering')
        require(room != 3 or self.arm not in ('local', 'late'), 'late learner got demonstrations')
        self.key = room*16+edge
        self.room = room
        self.revisit = bool(self.archive.seen[self.key])
        self.paid = self.seen = 0
        self.stopped = False
        self.likelihood = np.ones(2)
        self.trust = 0.
        if self.revisit:
            self.p = self.archive.read(self.key)
            return self.p
        self.code = RELATION[:, edge]
        if room == 3:
            gain = 1.
        elif self.arm in ('switch', 'late'):
            x = self.q.reshape(128, 3, 3, 3)
            self.q = ((1.-self.hazard)*x + self.hazard*x.mean(axis=room+1,
                                                             keepdims=True)).reshape(128, 27)
            gain = self.strength * MODES[:, room]
            self.trust = float(self.q.sum(0) @ gain)
        elif self.arm == 'recent':
            num, mass = self.count[room]
            gain = num/(mass+.5)
        else:
            gain = .75 if self.arm == 'tree' else 0.
        if room < 3 and self.arm not in ('switch', 'late'):
            self.trust = float(gain)
        self.sign = self.code[:, None]*gain
        centered = float(np.sum(self.q*self.sign))
        self.prior = self.p = .5 if abs(centered) < 1.e-12 else float(np.clip(.5+.5*centered, 0., 1.))
        return self.p

    def finish(self) -> float:
        require(self.key is not None and self.pending is None and self.seen > 0, 'unsettled task')
        step = 0.
        if not self.revisit:
            require(self.paid > 0, 'unconfirmed command')
            a, b = self.likelihood
            if self.arm == 'recent' and self.room < 3:
                # Soft correctness counts: posterior sign of the new answer × learned edge.
                certainty = (a-b)/(a+b)
                edge = float(self.q[:, 0] @ self.code)
                self.count[self.room] = self.decay*self.count[self.room] + [edge*certainty, 1.]
            if self.room == 3 or self.arm in ('switch', 'late', 'recent'):
                q = self.q * ((a+b)+(a-b)*self.sign)
                q /= q.sum()
                step = float(np.linalg.norm(q-self.q))
                self.q = q
            self.archive.register(self.key, self.p)
        self.key = None
        return step
