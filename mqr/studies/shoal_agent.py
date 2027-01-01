"""Protected semantic readout in an augmented space, with certified replacement."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.lagoon_agent import DIM, EYE, OFF, TEMP, Student, choice


@dataclass
class Update:
    """Immutable-by-convention candidate; none of these arrays alias the current model."""
    keys: np.ndarray
    labels: np.ndarray
    dual: np.ndarray
    inverse: np.ndarray
    step: float
    edit: bool
    drift: float


class Memory:
    """Unit keys [n,1024], private axes of length sqrt(penalty), eight output scores."""

    def __init__(self, table: bool = False, penalty: float = .5):
        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError("Private scale must be strictly positive")
        self.table = table
        self.penalty = penalty
        self.keys = np.empty((0, DIM))
        self.labels = np.empty(0, dtype=np.int64)
        self.dual = np.empty((0, 8))
        self.inverse = np.empty((0, 0))
        self.weights = np.full(5, .2)
        self.credit = np.array([.5, .5])
        self.path = self.drift = 0.
        self.links: dict[tuple, int] = {}

    def size(self) -> int:
        """Numeric payload, excluding the optional four-coordinate search index."""
        return sum(a.nbytes for a in (self.keys, self.labels, self.dual, self.inverse,
                                      self.weights, self.credit))

    def find(self, x: np.ndarray) -> int | None:
        """Use the short prefix only for speed. Check the full cue on every match."""
        i = self.links.get(tuple(x[:4]))
        if i is None:
            return None
        if np.array_equal(x, self.keys[i]):
            return i
        return next((j for j, y in enumerate(self.keys) if np.array_equal(x, y)), None)

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Evaluate [batch,1024] at the current extended keys, including repeat inputs."""
        k = x @ self.keys.T
        if self.table:
            result = k @ self.dual
        for j in range(len(x)):
            i = self.find(x[j])
            if i is not None:
                if self.table:
                    result[j] = EYE[self.labels[i]]
                else:
                    k[j, i] += self.penalty
        return result if self.table else k @ self.dual

    def prepare(self, x: np.ndarray, label: int) -> Update | None:
        """Propose the minimum length change with every other registered response fixed."""
        i = self.find(x)
        if i is not None and self.labels[i] == label:
            return None
        if i is None:
            keys = np.vstack([self.keys, x])
            labels = np.append(self.labels, label)
            similarity = self.keys @ x
            adj = self.inverse @ similarity
            norm2 = float(x @ x + self.penalty - similarity @ adj)
            if norm2 < self.penalty - 1.e-8:
                raise ArithmeticError("Lost a private coordinate")
            delta = EYE[label] - similarity @ self.dual
            v = np.append(-adj, 1.)
            inv = np.pad(self.inverse, (0, 1)) + np.outer(v, v) / norm2
            dual = np.vstack([self.dual, np.zeros(8)]) + np.outer(v, delta) / norm2
            step = np.linalg.norm(delta) / np.sqrt(norm2)
        else:
            keys, inv = self.keys.copy(), self.inverse.copy()
            labels = self.labels.copy()
            delta = EYE[label] - EYE[labels[i]]
            labels[i] = label
            dual = self.dual + np.outer(inv[:, i], delta)
            step = np.linalg.norm(delta) * np.sqrt(inv[i, i])
        gram = keys @ keys.T
        gram.flat[::len(keys)+1] += self.penalty
        if self.table:
            # Refit the primal predictions for a distinct same-information comparator.
            dual = np.linalg.solve(gram, EYE[labels])
            inv = np.linalg.inv(gram)
        drift = float(np.abs(gram @ dual - EYE[labels]).max())
        if not np.isfinite(drift) or drift > 1.e-8:
            raise ArithmeticError("Previous response constraint failed")
        return Update(keys, labels, dual, inv, float(step), i is not None, drift)

    def commit(self, step: Update | None) -> None:
        if step is not None:
            self.keys, self.labels = step.keys, step.labels
            self.dual, self.inverse = step.dual, step.inverse
            self.drift = max(self.drift, step.drift)
            self.path += step.step
            if not step.edit:
                self.links[tuple(self.keys[-1, :4])] = len(self.labels) - 1

    def prior(self, x: np.ndarray, peers: list[Memory]) -> tuple:
        """Mix role-local evidence and exact other-role matches using past receipts only."""
        scores = self.scores(x[None])[0]
        probs = np.exp(TEMP[:, None] * (scores - scores.max()))
        probs /= probs.sum(axis=1, keepdims=True)
        base = self.weights @ probs
        votes = np.zeros(8)
        if self.find(x) is None:
            for other in peers:
                j = other.find(x)
                if other is self or j is None:
                    continue
                for k in np.flatnonzero(other.labels == other.labels[j]):
                    anchor = other.keys[k]
                    l = self.find(anchor)
                    if l is not None:
                        votes[self.labels[l]] += np.exp(4. * (anchor @ x))
        if votes.sum() > 0:
            cross = votes / votes.sum()
            suggested = np.stack([base, .2 * base + .8 * cross])
            prior = self.credit @ suggested
        else:
            suggested = None
            prior = base
        return .98 * prior + .02 / 8, (probs, suggested)

    def reward(self, record: tuple, label: int) -> None:
        probs, blend = record
        w = self.weights * probs[:, label]
        self.weights = .95 * w / w.sum() + .05 / len(w)
        if blend is not None:
            a = self.credit * blend[:, label]
            self.credit = .95 * a / a.sum() + .025


class Revisable(Student):
    """Reuses E24 ring state, question selection, one-bit update and evidence gate."""

    def __init__(self, mode: str = 'edit'):
        if mode not in ('edit', 'local', 'table', 'queue', 'locked', 'cold', 'late'):
            raise ValueError('Unknown method')
        super().__init__('queue' if mode == 'queue' else 'semantic')
        self.arm = mode
        self.channels = [Memory(table=mode == 'table') for _ in OFF]

    def begin(self, x: np.ndarray) -> None:
        """Start from three 1024-D unit vectors; no context flag or correction signal."""
        if not self.settled or self.pending is not None:
            raise ValueError("Finish the previous lesson first")
        if (x.shape != (3, DIM) or not np.isfinite(x).all() or
                not np.allclose(np.linalg.norm(x, axis=1), 1., atol=1.e-6, rtol=0)):
            raise ValueError("Invalid three semantic cues")
        self.active = x.copy()
        peers = [] if self.arm == 'local' else self.channels
        proposals = [c.prior(row, peers) for c, row in zip(self.channels, x)]
        self.predicted = [src for _, src in proposals]
        a, b, c = (prior for prior, _ in proposals)
        self.mass = a[:, None, None] * b[None, :, None] * c[None, None, :]
        if self.arm == 'cold':
            self.mass.fill(1. / self.mass.size)
        self.q = choice(self.mass)
        self.evidence = 0.
        self.n = self.t = 0
        self.settled = self.accepted = False
        self.meter['open'] += 1
        self.meter['links'] += sum(pair[1] is not None for pair in self.predicted)

    def _promote(self) -> None:
        labels = np.asarray(self.q) - OFF
        changes = [c.prepare(x, int(y)) for c, x, y in zip(self.channels, self.active, labels)]
        if self.arm == 'locked' and any(s is not None and s.edit for s in changes):
            self.meter['refused'] += 1
            self.finish()
            return
        self.meter['peak_proposal'] = max(self.meter['peak_proposal'],
            sum(a.nbytes for s in changes if s is not None
                for a in (s.keys, s.labels, s.dual, s.inverse)))
        for c, change, rec, y in zip(self.channels, changes, self.predicted, labels):
            if change is not None:
                self.meter['edit' if change.edit else 'write'] += 1
            c.commit(change)
            c.reward(rec, int(y))
        self.accepted = self.settled = True
        self.mass = None
        self.meter['accepted'] += 1
        self.q = tuple(map(int, self.stored(self.active[None])[0]))

