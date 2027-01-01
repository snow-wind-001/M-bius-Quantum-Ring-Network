"""Online orthogonal memory with a frozen LM's two-token margin. No label generator."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def unit(x: np.ndarray) -> np.ndarray:
    """Normalize the last axis, leaving an all-zero vector unchanged."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def compress(x: np.ndarray, count: int, width: int, power: float) -> np.ndarray:
    """Label-free partial whitening. Only the first count rows define the basis."""
    centered = x - x[:count].mean(axis=0)
    _, s, v = np.linalg.svd(centered[:count], full_matrices=False)
    scale = np.maximum(s[:width] / s[0], 1e-5)**power
    return unit((centered @ v[:width].T) / scale)


@dataclass(frozen=True)
class Language:
    """Frozen event code, question features, base margins and hidden injection scale."""

    event: np.ndarray
    query: np.ndarray
    base: np.ndarray
    scale: np.ndarray

    @classmethod
    def load(cls, path: Path, d: int = 20, strength: float = 3.0) -> Language:
        """Cache uses [2,100,D] events and [24,D] pre-RMSNorm queries."""
        with np.load(path, allow_pickle=False) as data:
            events = data['event'].astype(float)
            questions = data['question'].astype(float)
            v = data['v'].astype(float)
            eps = float(data['eps'])
        # No class assignments, earlier labels or test strings in either PCA fit.
        event = compress(events.reshape(200, -1), 200, d, .35).reshape(2, 100, d)
        q = compress(questions, 12, 11, .65)
        query = unit(np.column_stack((np.full(len(q), .35), q)))
        scale = strength * np.sqrt(np.mean(questions**2, axis=1) + eps)
        return cls(event, query, questions @ v / scale, scale)

    def writes(self, moves: np.ndarray) -> np.ndarray:
        """Look up only the four displayed move strings by colour and point."""
        return self.event[np.arange(4) % 2, moves]


def rotate(writes: np.ndarray, sign: int) -> np.ndarray:
    """Two-slot orthogonal shift [u,v] -> [sign*v,u] followed by a write."""
    if sign not in (-1, 1) or writes.shape[1] != 4:
        raise ValueError('Use four writes and sign +/-1')
    u = np.zeros_like(writes[:, 0])
    v = u.copy()
    for x in writes.transpose(1, 0, 2):
        u, v = sign*v + x, u
    return np.stack((v, u), axis=1)


def projected(p: np.ndarray, normals: np.ndarray, slack: np.ndarray) -> np.ndarray:
    """Dual coordinate sweeps for G p >= -.95 slack. A finite check follows."""
    gram = normals @ normals.T
    deficit = -.95 * np.maximum(slack, 0) - normals @ p
    if not np.any(deficit > 0):
        return p
    dual = np.zeros(len(slack))
    for _ in range(48):
        for j in range(len(slack)):
            if gram[j, j] > 1e-15:
                dual[j] = max(0., dual[j] + (deficit[j] - gram[j] @ dual) / gram[j, j])
        if np.max(deficit - gram @ dual) <= 1e-10:
            break
    return p + normals.T @ dual


class Student:
    """One question-conditioned matrix, with optional growth and fixed old score features."""

    def __init__(self, lm: Language, *, memory: str = 'signed', guard: str = 'project',
                 composition: bool = True, conditioned: bool = True, reg: float = .75):
        if memory not in ('signed', 'sum', 'grow', 'replace', 'both'):
            raise ValueError(memory)
        if guard not in ('project', 'backtrack', 'none'):
            raise ValueError(guard)
        self.lm = lm
        self.memory, self.guard = memory, guard
        self.composition, self.conditioned, self.reg = composition, conditioned, reg
        self.signs = {'both': [1, -1], 'signed': [-1]}.get(memory, [1])
        self.d = lm.event.shape[-1]
        self.bank_width = 2*self.d + self.d**2
        self.w = np.zeros((1 + len(self.signs)*self.bank_width,
                           lm.query.shape[-1] if conditioned else 1))
        self.skills: list[np.ndarray] = []
        self.saved: list[tuple] = []
        self.n = 0
        self.operations: list[dict] = []

    def context(self, q: int) -> np.ndarray:
        return self.lm.query[q] if self.conditioned else np.ones(1)

    def state(self, moves: np.ndarray) -> np.ndarray:
        return np.concatenate([rotate(self.lm.writes(moves), s) for s in self.signs], axis=1)

    def design(self, state: np.ndarray) -> np.ndarray:
        """Every pair supplies linear and all cross terms. No coordinate labels."""
        terms = [np.ones((len(state), 1))]
        for i in range(len(self.signs)):
            a, b = unit(state[:, 2*i]), unit(state[:, 2*i+1])
            terms.extend((a, b, (a[:, :, None]*b[:, None, :]).reshape(len(a), -1)))
        x = np.column_stack(terms)
        if not self.skills:
            return x
        # The archived scores use only the linear part of each earlier response.
        # Snapshot arrays are learned from past observations, no target rule index.
        last = x[:, -self.bank_width:][:, :2*self.d]
        old = np.clip(last @ np.stack(self.skills).T, -1.5, 1.5)
        extras = [old[:, j:j+1]*last for j in range(len(self.skills))]
        if len(self.skills) == 2:
            extras.append((old[:, 0]*old[:, 1])[:, None])
        return np.column_stack([x] + extras)

    def predict(self, state: np.ndarray, q: int) -> tuple[np.ndarray, np.ndarray]:
        """Return signed decisions and raw numerator shifts for the native LM head."""
        correction = self.design(state) @ (self.w @ self.context(q))
        return np.where(self.lm.base[q] + correction >= 0, 1, -1), correction*self.lm.scale[q]

    def anchors(self) -> tuple[np.ndarray, np.ndarray]:
        """Current normals and exact slack at the deployed linear numerator."""
        normals, slack = [], []
        for state, q, y, floor in self.saved:
            x = self.design(state)
            context = self.context(q)
            rows = (y[:, None, None]*x[:, :, None]*context).reshape(len(x), -1)
            normals.append(rows)
            slack.append(rows @ self.w.ravel() + y*self.lm.base[q] - floor)
        return np.vstack(normals), np.concatenate(slack)

    def retain(self, state: np.ndarray, q: int, y: np.ndarray, *, reuse: bool,
               random_control: np.random.Generator | None = None) -> None:
        """At a phase boundary retain at most five correct, paid examples per skill."""
        if reuse and self.composition and len(self.skills) < 2:
            start = 1 + (len(self.signs)-1) * self.bank_width
            skill = (self.w @ self.context(q))[start:start+2*self.d].copy()
            if random_control is not None:
                skill = np.linalg.norm(skill)*unit(random_control.normal(size=len(skill)))
            self.skills.append(skill)
            width = self.design(state[:1]).shape[1]
            self.w = np.pad(self.w, ((0, width-len(self.w)), (0, 0)))
        if self.guard == 'none':
            return
        m = y * (self.lm.base[q] + self.design(state) @ (self.w @ self.context(q)))
        ids = np.flatnonzero(m > 1e-8)[:5]
        if len(ids):
            self.saved.append((state[ids].copy(), q, y[ids].copy(), .35*m[ids]))

    def feedback(self, state: np.ndarray, q: int, y: np.ndarray) -> dict:
        """Proximal fit on 16 already committed binary rewards, then finite checks."""
        if len(y) != 16 or not np.all(np.abs(y) == 1):
            raise ValueError('One signed target for each of 16 committed actions')
        self.n += len(y)
        x = self.design(state)
        c = self.context(q)
        err = y - self.lm.base[q] - x @ (self.w @ c)
        solved = np.linalg.solve(x @ x.T + self.reg*np.eye(len(x)), err)
        delta = np.outer(x.T @ solved, c)
        raw = float(np.linalg.norm(delta))
        projected_step, halvings, minimum = False, 0, None
        if self.saved:
            g, slack = self.anchors()
            if np.min(slack) < -1e-8:
                raise RuntimeError('Anchor violated before transaction')
            if self.guard == 'project' and np.min(slack + g @ delta.ravel()) < 0:
                delta = projected(delta.ravel(), g, slack).reshape(self.w.shape)
                projected_step = True
            while np.min(slack + g @ delta.ravel()) < -1e-10:
                if halvings == 20:
                    delta.fill(0)
                    break
                delta *= .5
                halvings += 1
        if not np.isfinite(delta).all():
            raise FloatingPointError('Candidate update is not finite')
        if np.linalg.norm(delta) < 1e-10:
            delta.fill(0)
        self.w += delta
        if self.saved:
            minimum = float(self.anchors()[1].min())
            if minimum < -1e-8:
                raise RuntimeError('Anchor violated after transaction')
        operation = 'fit'
        # A paid conflicting pair certifies a collision in the current sum code.
        # Only the next complete observation may enter the new branch.
        if self.signs == [1] and self.memory in ('grow', 'replace') and not self.saved:
            collision = any(np.array_equal(state[i], state[j]) and y[i] != y[j]
                            for i in range(len(y)) for j in range(i))
            if collision and not self.skills:
                operation = self.memory
                if self.memory == 'grow':
                    self.signs.append(-1)
                    self.w = np.pad(self.w, ((0, self.bank_width), (0, 0)))
                else:
                    self.signs = [-1]
                    # Compare the deployed step with the old weights. The discarded
                    # sum-code coefficients never act on the new difference code.
                    delta[1:] -= self.w[1:]
                    self.w[1:] = 0
        receipt = dict(t=self.n, raw=raw, step=float(np.linalg.norm(delta)),
                       projected=projected_step, halves=halvings, slack=minimum,
                       operation=operation, accepted=bool(np.linalg.norm(delta) > 0))
        self.operations.append(receipt)
        return receipt

    def resources(self) -> dict:
        """Persistent float64 arrays. Common LM cache, solver and Python overhead excluded."""
        protected = sum(s.nbytes + y.nbytes + f.nbytes for s, _, y, f in self.saved)
        return dict(coefficients=int(self.w.size), readout_bytes=self.w.nbytes,
                    state_bytes=len(self.signs)*2*self.d*8, anchors_bytes=protected,
                    skills_bytes=sum(a.nbytes for a in self.skills), rings=len(self.signs))
