"""E6. Causal question memory, orthogonal writes and folded behavior updates."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np

from mqr.studies.bridge_student import unit


@dataclass(frozen=True)
class Query:
    """A unit vector and the retained Qwen two-token numerator in training units."""

    cue: np.ndarray
    bias: float
    scale: float


def design(state: np.ndarray) -> np.ndarray:
    """[N,2,d] -> [N,1+2d+d²]. No history or question metadata in the dictionary."""
    a, b = unit(state[:, 0]), unit(state[:, 1])
    return np.column_stack((np.ones(len(a)), a, b,
                            (a[:, :, None]*b[:, None, :]).reshape(len(a), -1)))


def phase_states(writes: np.ndarray, cutoffs: Sequence[int]) -> dict[int, np.ndarray]:
    """Orthogonal signed shift at each event. Read in the frame of the initial clock.

    0 means open throughout. h[t]=J h[t-1]+1(t<=k)[e[t],0]. A closed gate
    preserves the rotating state. Compute J^(-t)h[t] by a change of coordinates.
    """
    if writes.ndim != 3 or writes.shape[1] == 0 or not cutoffs or min(cutoffs) < 0:
        raise ValueError('Expected a nonempty [batch,time,d] and nonnegative cutoffs')
    states = {}
    acc = np.zeros((len(writes), 2, writes.shape[2]), dtype=writes.dtype)
    for t, e in enumerate(writes.transpose(1, 0, 2)):
        acc[:, t % 2] += (-1 if (t//2) % 2 == 0 else 1)*e
        if t+1 in cutoffs:
            states[t+1] = acc.copy()
        if 0 not in cutoffs and t+1 >= max(cutoffs):
            break
    return {k: states.get(k, acc) for k in cutoffs}


def metric(rows: np.ndarray, directions: Sequence[np.ndarray]) -> np.ndarray:
    """Apply I+LL' along the last axis without materializing either L or M."""
    if not directions:
        return rows
    d = len(directions[0])//2
    if rows.shape[-1] != (1+d)**2:
        raise ValueError('Feature width and skill vectors disagree')
    out = rows.copy(order='C')
    c = rows[..., 1+2*d:].reshape(-1, d, d)
    v = out[..., 1+2*d:].reshape(-1, d, d)
    p, q = np.split(np.stack(directions), 2, axis=1)
    v += (p.T @ p) @ c + c @ (q.T @ q)
    for i, j in combinations(range(len(p)), 2):
        z = np.outer(p[i], q[j]) + np.outer(p[j], q[i])
        v += (c*z).sum((1, 2))[:, None, None]*z
    return out


def fit_step(x: np.ndarray, residual: np.ndarray, c: np.ndarray,
             directions: Sequence[np.ndarray], reg: float = .75) -> np.ndarray:
    """One folded proximal update [feature,context], shared unit cue per window."""
    if reg <= 0 or not np.isclose(c @ c, 1.):
        raise ValueError('Need positive regularization and a unit query context')
    xm = metric(x, directions)
    v = np.linalg.solve(xm @ x.T + reg*np.eye(len(x)), residual)
    return np.outer(xm.T @ v, c)


def protect(step: np.ndarray, g: np.ndarray, slack: np.ndarray,
            directions: Sequence[np.ndarray]) -> tuple[np.ndarray, int]:
    """Use the metric for the constraint corrections too. Recheck the finite step."""
    if slack.min() < -1e-8:
        raise RuntimeError('Old floor infeasible before update')
    flat = step.ravel()
    if np.min(slack + g @ flat) >= 0:
        return step, 0
    mg = metric(g.reshape(len(g), *step.shape).transpose(0, 2, 1),
                directions).transpose(0, 2, 1).reshape(g.shape)
    gram = g @ mg.T
    dual = np.zeros(len(slack))
    target = -.95*np.maximum(slack, 0)-g @ flat
    for _ in range(48):
        for j in range(len(dual)):
            if gram[j, j] > 1e-15:
                dual[j] = max(0., dual[j]+(target[j]-gram[j] @ dual)/gram[j, j])
        if np.max(target-gram @ dual) < 1e-10:
            break
    flat = flat + dual @ mg
    for halves in range(21):
        if np.min(slack+g @ flat) >= -1e-10:
            return flat.reshape(step.shape), halves
        flat *= .5
    return np.zeros_like(step), 21


class WriteSearch:
    """Select a causal time gate by delayed prediction loss, then discard the shadows."""

    def __init__(self, d: int, gates: tuple[int, ...] = (0, 2, 4, 6, 8)):
        self.gates = gates
        self.risk = {k: 0. for k in gates}
        self.probes = {k: np.zeros((d+1)**2) for k in gates}
        self.selected = gates[0]
        self.seen = 0
        self.peak = sum(a.nbytes for a in self.probes.values())

    def update(self, states: dict[int, np.ndarray], y: np.ndarray) -> None:
        """Independent pre-update losses using only the current paid window."""
        if not self.probes:
            return
        for k, v in self.probes.items():
            x = design(states[k])
            residual = y-x @ v
            self.risk[k] += float(residual @ residual)
            v += x.T @ np.linalg.solve(x @ x.T + .75*np.eye(len(x)), residual)
        self.seen += len(y)
        self.selected = min(self.risk, key=self.risk.get)
        if self.seen >= 64:
            self.probes.clear()


class Learner:
    """A fixed-width readout with a bounded dictionary of paid question bindings."""

    def __init__(self, width: int, *, knowledge: str = 'two', guard: bool = True,
                 gates: tuple[int, ...] = (0, 2, 4, 6, 8), seed: int = 0, slots: int = 12,
                 shared: float = .40):
        if knowledge not in ('plain', 'one', 'two', 'random') or not 0 <= shared < 1:
            raise ValueError('Invalid learning configuration')
        self.width = width
        self.search = WriteSearch(width, gates)
        self.guard = guard
        self.knowledge = knowledge
        self.rng = np.random.default_rng(seed)
        self.w = np.zeros(((width+1)**2, slots+1))
        self.context = np.column_stack([np.full(slots, shared),
                                        np.eye(slots)*np.sqrt(1.-shared**2)])
        self.keys: list[np.ndarray] = []
        self.bindings: list[int] = []
        self.directions: list[np.ndarray] = []
        self.anchors: list[tuple] = []
        self.n = 0
        self.log: list[dict] = []

    def route(self, query: Query) -> tuple[int, float]:
        """Nearest preceding utterance, or -1 for empty memory."""
        if not self.keys:
            return -1, -1.
        sim = np.stack(self.keys) @ query.cue
        i = int(sim.argmax())
        return self.bindings[i], float(sim[i])

    def _column(self, slot: int) -> np.ndarray:
        return self.w @ self.context[slot] if slot >= 0 else np.zeros(len(self.w))

    def score(self, x: np.ndarray, query: Query) -> np.ndarray:
        """Score before seeing any rewards. The calling environment owns the labels."""
        slot, _ = self.route(query)
        return query.bias + x @ self._column(slot)

    def _assign(self, x: np.ndarray, query: Query, y: np.ndarray) -> tuple[int, bool]:
        slot, similarity = self.route(query)
        if similarity > 1.-1e-9:
            return slot, False
        count = max(self.bindings, default=-1)+1
        # Credit a new form to a known behavior only on current paid answers.
        if count:
            scores = query.bias + x @ (self.w @ self.context[:count].T)
            agrees = np.mean(np.where(scores >= 0, 1, -1) == y[:, None], axis=0)
            risk = np.mean((scores-y[:, None])**2, axis=0)
            valid = np.flatnonzero(agrees >= .75)
            if len(valid):
                slot = int(valid[risk[valid].argmin()])
            elif count < len(self.context):
                slot = count
        else:
            slot = 0
        if len(self.keys) < 3*len(self.context):
            self.keys.append(query.cue.copy())
            self.bindings.append(slot)
        return slot, True

    def _constraints(self) -> tuple[np.ndarray, np.ndarray]:
        rows, thresholds = [], []
        for x, slot, floor in self.anchors:
            rows.append((x[:, :, None]*self.context[slot]).reshape(len(x), -1))
            thresholds.append(floor)
        g = np.vstack(rows)
        return g, g @ self.w.ravel()-np.concatenate(thresholds)

    def learn(self, states: dict[int, np.ndarray], query: Query, y: np.ndarray) -> dict:
        """Receive signed labels reconstructed after the 16 committed decisions."""
        if y.shape != (16,) or not np.all(np.abs(y) == 1):
            raise ValueError('One signed feedback window required')
        if not np.isfinite(query.cue).all() or not np.isfinite(query.bias):
            raise ValueError('Invalid query')
        x = design(states[self.search.selected])
        if not np.isfinite(x).all():
            raise ValueError('Invalid event')
        slot, bound = self._assign(x, query, y)
        c = self.context[slot]
        residual = y-query.bias-x @ self._column(slot)
        step = fit_step(x, residual, c, self.directions)
        raw = float(np.linalg.norm(step))
        projected, halves, minimum = False, 0, None
        if self.anchors:
            g, slack = self._constraints()
            if np.min(slack + g @ step.ravel()) < 0:
                projected = True
                step, halves = protect(step, g, slack, self.directions)
        new_w = self.w + step
        if not np.isfinite(new_w).all():
            raise FloatingPointError('Numerical transaction refused')
        if self.anchors:
            minimum = float(np.min(slack + g @ (new_w-self.w).ravel()))
            if minimum < -1e-8:
                raise RuntimeError('Anchor floor violated')
        self.w = new_w
        self.search.update(states, y)
        self.n += len(y)
        receipt = dict(n=self.n, slot=slot, bound=bound, used=len(self.directions),
                       gate=self.search.selected, raw=raw, step=float(np.linalg.norm(step)),
                       projected=projected, halves=halves, slack=minimum)
        self.log.append(receipt)
        return receipt

    def retain(self, states: dict[int, np.ndarray], query: Query, y: np.ndarray,
               *, store_direction: bool) -> None:
        """Retain up to five correct paid examples, plus the optional learned direction."""
        if self.search.probes:
            raise RuntimeError('Lock the write gate before protecting any old score')
        slot, sim = self.route(query)
        if slot < 0 or sim < 1.-1e-9:
            raise RuntimeError('Only previously observed prompts may be archived')
        v = self._column(slot)
        x = design(states[self.search.selected])
        margin = y*(query.bias + x @ v)
        if store_direction and len(self.directions) < {'plain': 0, 'one': 1}.get(self.knowledge, 2):
            skill = v[1:1+2*self.width].copy()
            if self.knowledge == 'random':
                skill = np.concatenate([unit(self.rng.standard_normal(self.width))*np.linalg.norm(a)
                                        for a in np.split(skill, 2)])
            self.directions.append(skill)
        if self.guard:
            if len(self.anchors) >= len(self.context):
                raise RuntimeError('Protection memory full, explicit revalidation required')
            ids = np.flatnonzero(margin > 1e-7)[:5]
            if len(ids):
                self.anchors.append((y[ids, None]*x[ids], slot,
                                     .35*margin[ids]-y[ids]*query.bias))

    def cost(self) -> dict:
        return dict(weights=self.w.size, weight_bytes=self.w.nbytes, state_bytes=2*self.width*8,
                    protected_bytes=sum(a.nbytes+b.nbytes for a, _, b in self.anchors),
                    skill_bytes=sum(a.nbytes for a in self.directions),
                    key_bytes=sum(a.nbytes for a in self.keys), context_bytes=self.context.nbytes,
                    active_slots=len(set(self.bindings)), keys=len(self.keys),
                    probe_peak=self.search.peak, labels=self.n)
