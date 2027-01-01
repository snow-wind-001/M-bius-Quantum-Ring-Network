"""Projected, immediate installation of online readout estimates in a fixed-size matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.loom_balance import Mix
from mqr.studies.loom_bank import Axis
from mqr.studies.loom_filter import D, WIDTH
from mqr.studies.loom_switch import Tracking

SEEN_LIMIT = 36
CAP = 8.
PENALTY = 12.


@dataclass(frozen=True)
class Plan:
    """Certificate for one key and fixed protected set, valid until the set changes."""
    u: np.ndarray
    rank: int
    status: str
    gain: float
    old_energy: float
    plain_energy: float


def projection(key: np.ndarray, old: np.ndarray, mode: str = 'soft',
               penalty: float = PENALTY, cap: float = CAP) -> Plan:
    """For unit [d] key and [p,d] old keys, plan the minimum-cost exact response change."""
    if (key.ndim != 1 or old.ndim != 2 or old.shape[1] != len(key)
            or not np.isfinite(key).all() or not np.isfinite(old).all()
            or abs(float(key @ key)-1.) > 1.e-9 or penalty < 0. or cap < 1.
            or not np.isfinite([penalty,cap]).all()):
        raise ValueError('Finite old rows, unit query and valid budgets required')
    base = float(np.linalg.norm(old @ key)**2)
    rank = -1
    if mode == 'free':
        u = key.copy()
    elif mode == 'soft':
        gram = np.eye(len(key)) + penalty*(old.T @ old)
        v = np.linalg.solve(gram,key)
        u = v / (v @ key)
    elif mode == 'hard':
        _, s, vt = np.linalg.svd(old,full_matrices=True)
        rank = int((s > 1.e-10).sum())
        v = vt[rank:].T @ (vt[rank:] @ key)
        residual = float(np.linalg.norm(v))
        if rank == len(key) or residual < 1.e-10 or residual < 1/cap:
            reason = 'rank' if rank == len(key) else ('span' if residual < 1.e-10 else 'gain')
            return Plan(np.zeros_like(key),rank,reason,0.,0.,base)
        u = v / (v @ key)
    else:
        raise ValueError(mode)
    energy = float(np.linalg.norm(old @ u)**2)
    if abs(float(u @ key)-1.) > 1.e-9 or energy > base+1.e-8:
        raise ArithmeticError('Invalid feasible direction')
    if mode == 'hard' and energy > 1.e-16:
        raise ArithmeticError('Hard constraint lost')
    return Plan(u,rank,'accept',float(np.linalg.norm(u)),energy,base)


def install(matrix: np.ndarray, key: np.ndarray, target: np.ndarray, plan: Plan) -> float:
    """In-place [d,p] update. Target [p] is the current, already paid local estimate."""
    if (matrix.shape != (len(key),len(target)) or key.shape != plan.u.shape
            or not np.isfinite(target).all() or not np.isfinite(matrix).all()):
        raise ValueError('Bad installation dimensions or nonfinite data')
    if plan.status != 'accept':
        return 0.
    if abs(float(key @ plan.u)-1.) > 1.e-9:
        raise ValueError('Plan does not apply to this key')
    delta = target-key @ matrix
    matrix += np.outer(plan.u,delta)
    if np.max(np.abs(key @ matrix-target)) > 1.e-8:
        raise ArithmeticError('Response not installed')
    return plan.gain * float(np.linalg.norm(delta))


@dataclass(frozen=True)
class Config:
    width: int
    kind: str
    transfer: bool = True

    def __post_init__(self):
        if self.kind not in ('soft','hard','free','exact','address','nearest'):
            raise ValueError(self.kind)
        if self.width not in (24,36) or (self.kind in ('address','exact') and self.width != 36):
            raise ValueError(self.width)


ARMS = {
    'soft24': Config(24,'soft'), 'free24': Config(24,'free'),
    'cold_soft24': Config(24,'soft',False), 'cold_free24': Config(24,'free',False),
    'hard24': Config(24,'hard'), 'soft36': Config(36,'soft'),
    'free36': Config(36,'free'), 'hard36': Config(36,'hard'),
    'exact36': Config(36,'exact'), 'address36': Config(36,'address'),
    'nearest24': Config(24,'nearest'), 'nearest36': Config(36,'nearest'),
}


class Codes:
    """Per-phrase scores [72,6]. No simulator topic, cross-phrase mapping or training labels."""

    def __init__(self, logits: np.ndarray):
        if logits.shape != (72,WIDTH) or not np.isfinite(logits).all():
            raise ValueError('Expected 72 public channel vectors')
        exp = np.exp(logits-logits.max(1,keepdims=True))
        self.prob = exp/exp.sum(1,keepdims=True)
        self.channel = logits.argmax(1)
        self.project = np.linalg.qr(np.random.default_rng(330009).normal(size=(36,24)))[0]

    def address(self, key: tuple) -> int:
        return int(6*self.channel[key[0]]+self.channel[key[1]])

    def rows(self, keys: list, width: int) -> np.ndarray:
        if not keys:
            return np.empty((0,width))
        i,j = np.array(keys).T
        x = (self.prob[i,:,None]*self.prob[j,None,:]).reshape(-1,36)
        if width == 24:
            x = x @ self.project
        return x / np.linalg.norm(x,axis=1,keepdims=True)


class Readout:
    """Bounded storage of [width,12] parameters, plus key IDs and a single active plan."""

    def __init__(self, config: Config, codes: Codes):
        self.config, self.codes = config, codes
        self.shared = config.kind in ('soft','free','hard')
        self.W = np.zeros((config.width,D))
        self.keys = []
        self.active = None
        self.plan = None
        self.pointer = 0
        self.energy = self.free_energy = self.step = 0.
        self.accepted = 0

    def prepare(self, key: tuple) -> bool:
        """Prepare before the first offer. A failed hard plan takes no feedback."""
        self.active = key
        self.accepted = 0
        self.energy = self.free_energy = self.step = 0.
        self.plan = None
        if self.shared:
            self.z = self.codes.rows([key],self.config.width)[0]
            k = self.codes.rows(self.keys,self.config.width)
            self.plan = projection(self.z,k,self.config.kind)
            return self.plan.status == 'accept'
        return True

    def close(self) -> None:
        if self.shared and self.accepted:
            self.keys.append(self.active)
        self.active = self.plan = None

    def read(self, keys: list) -> np.ndarray:
        """Return independent [query,12] predictions, without appending or caching any key."""
        if self.shared:
            return self.codes.rows(keys,self.config.width) @ self.W
        if self.config.kind == 'address':
            return self.W[[self.codes.address(k) for k in keys]]
        if not self.keys:
            return np.zeros((len(keys),D))
        lookup = {k:i for i,k in enumerate(self.keys)}
        if self.config.kind == 'nearest':
            sim = self.codes.rows(keys,36) @ self.codes.rows(self.keys,36).T
            index = sim.argmax(1)
            return self.W[[lookup.get(k,j) for k,j in zip(keys,index)]]
        out = np.zeros((len(keys),D))
        for i,key in enumerate(keys):
            if key in lookup:
                out[i] = self.W[lookup[key]]
        return out

    def active_value(self, key: tuple) -> np.ndarray:
        if self.shared and self.active == key:
            return self.z @ self.W
        return self.read([key])[0]

    def publish(self, target: np.ndarray) -> float:
        """Commit immediately, retaining no historical private targets."""
        if self.active is None:
            raise ValueError('No active lesson')
        if self.shared:
            if self.plan.status != 'accept':
                raise ValueError('Refused key')
            d = target-self.z @ self.W
            self.energy += self.plan.old_energy * float(d @ d)
            self.free_energy += self.plan.plain_energy * float(d @ d)
            step = install(self.W,self.z,target,self.plan)
        else:
            if self.config.kind == 'address':
                j = self.codes.address(self.active)
            elif self.active in self.keys:
                j = self.keys.index(self.active)
            elif len(self.keys)<len(self.W):
                j = len(self.keys)
                self.keys.append(self.active)
            else:
                j = self.pointer
                self.keys[j] = self.active
                self.pointer = (j+1)%len(self.W)
            step = float(np.linalg.norm(target-self.W[j]))
            self.W[j] = target
        self.step += step
        self.accepted += 1
        return step


class Guarded(Tracking):
    """E32C acquisition and gating. All deployed predictions read from the same store."""

    def __init__(self, config: Config, codes: Codes):
        super().__init__(codes.channel)
        self.memory = Readout(config,codes)
        self.seen = set()

    def prior(self, key: tuple) -> tuple:
        if not self.memory.config.transfer:
            return np.eye(D),[0,0]
        return super().prior(key)

    @property
    def w(self) -> np.ndarray:
        return self.memory.active_value(self.key)

    def seal(self) -> None:
        if self.pending is not None:
            raise ValueError('Pending receipt')
        if self.key is None:
            return
        if self.memory.active is not None:
            if self.live is not None and self.live[0].n and self.memory.config.transfer:
                w = self.w
                for j,k in enumerate(self.key):
                    index = (j,int(self.channels[k]))
                    if index not in self.axes:
                        self.axes[index] = Axis()
                    self.axes[index].add(w[j*WIDTH:(j+1)*WIDTH])
            self.memory.close()
        self.live = self.key = None

    def listen(self, key: tuple) -> bool:
        if self.pending is not None:
            raise ValueError('Pending offer')
        if key == self.key:
            return self.live is not None
        self.seal()
        if key in self.seen:
            self.key = key
            self.turn = 0
            return False
        if len(self.seen) == SEEN_LIMIT:
            raise ValueError('Study key inventory exhausted')
        self.seen.add(key)
        if not self.memory.prepare(key):
            self.key = key
            self.turn = 0
            return False
        return super().listen(key)

    def propose(self, key: tuple, delta: np.ndarray, selected: bool | None = None) -> tuple:
        _, buy, margin = super().propose(key,delta,selected)
        _, x, _, scores = self.pending
        choice = int(self.w @ x > 0)
        self.pending = (choice,x,buy,scores)
        return choice,buy,margin

    def settle(self, correct: bool | None) -> float:
        super().settle(correct)
        if correct is None:
            return 0.
        return self.memory.publish(Mix.w.fget(self))
