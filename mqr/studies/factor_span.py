"""E8 ordered frozen embeddings and regularized orthogonal online interpolation."""
from __future__ import annotations

import hashlib

import numpy as np

from mqr.studies.compose_student import snapshot_query
from mqr.studies.factor_student import Book
from mqr.studies.relay_student import Query
from mqr.studies.relay_language import lexemes, unit

REG = .001


class Spans:
    """No task-specific segmentation. Relative-distance products keep local word order."""

    def __init__(self, width: int = 1024):
        rng = np.random.default_rng(8401)
        self.mean = rng.normal(size=(width, 512))
        self.left = rng.normal(size=(width, 384))
        self.right = rng.normal(size=(width, 384))
        self.distance = rng.choice([-1., 1.], size=(6, 384))

    def cue(self, vectors: np.ndarray, *, singles: bool = False) -> np.ndarray:
        """From [words,width] to a 512-D unit vector using fixed projections."""
        if (vectors.ndim != 2 or not len(vectors) or vectors.shape[1] != len(self.left)
                or not np.isfinite(vectors).all()):
            raise ValueError('Invalid word features')
        x = unit(vectors)
        single = x.mean(0) @ self.mean
        if singles:
            return unit(single)
        a, b = x @ self.left, x @ self.right
        pair = np.zeros(self.left.shape[1])
        for d, code in enumerate(self.distance, start=1):
            pair += np.sum(a[:-d]*b[d:], axis=0)*code
        return unit(np.r_[unit(single[:128]), unit(pair)])

    def random(self, text: str) -> np.ndarray:
        """Matched random table, independent of teaching and held-out labels."""
        def vector(word):
            raw = hashlib.blake2b(word.encode(), digest_size=8).digest()
            rng = np.random.default_rng(int.from_bytes(raw, 'little'))
            return rng.normal(size=len(self.left))
        return self.cue(np.stack([vector(w) for w in lexemes(text)]))


class Augmented(Book):
    """Add private query coordinates lazily. Only the small coefficients are stored."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.f.shape[1]-16 < len(self.base.atoms):
            raise ValueError('Need at least three atomic skills')
        self.f[:, :-16] = 0.
        self.f[np.arange(len(self.f))[:, None], self.p[:, :2]] = 1/np.sqrt(2.)
        self.private = np.zeros((self.w.shape[0], 0))
        self.last_norm = 0.

    def score_vector(self, row: np.ndarray) -> np.ndarray:
        value = self.w @ row
        if len(self.c):
            found = np.flatnonzero(np.sum((self.c-row)**2, axis=1) < 1e-12)
            if len(found):
                value += np.sqrt(REG)*self.private[:, found[0]]
        return value

    def prior(self, q: Query) -> tuple:
        q = snapshot_query(q, self.base.keys)
        row = np.r_[1., q.cue]
        if not len(self.c) or (self.mode == 'flat' and self._binding(row) is None):
            return np.full(len(self.p), 1/len(self.p)), None
        logits = self.f @ self.score_vector(row)
        mass = np.exp(6*(logits-logits.max()))
        return mass/mass.sum(), int(logits.argmax())

    def _step(self, rows: np.ndarray, label: np.ndarray) -> np.ndarray:
        n = len(self.c)
        a = np.linalg.solve(self.c @ self.c.T+REG*np.eye(n), self.c @ rows.T).T
        z = rows-a @ self.c
        private = np.sqrt(REG)*np.column_stack((-a, np.eye(len(rows))))
        gram = z @ z.T+private @ private.T
        gain = np.linalg.solve(gram, label-rows @ self.w.T).T
        dw, dp = gain @ z, gain @ private
        self.last_norm = float(np.hypot(np.linalg.norm(dw), np.linalg.norm(dp)))
        self.private = np.pad(self.private, ((0, 0), (0, len(rows))))+dp
        return dw

    def register(self, queries: tuple[Query, Query], index: int) -> tuple[str, float]:
        previous = self.private, self.last_norm
        try:
            result, step = super().register(queries, index)
        except Exception:
            self.private, self.last_norm = previous
            raise
        if result in ('add','bind'):
            return result, self.last_norm
        self.private, self.last_norm = previous
        return result, step

    def check(self) -> float:
        if not len(self.ids):
            return 0.
        estimate = self.c @ self.w.T+np.sqrt(REG)*self.private.T
        error = float(np.max(np.abs(estimate-self.f[self.ids])))
        if (not np.isfinite(error) or error > 1e-8 or
                not np.array_equal(np.argmax(estimate @ self.f.T, axis=1), self.ids)):
            raise ArithmeticError('Protected old program changed')
        return error

    def cost(self) -> dict:
        out = super().cost()
        out['private'] = self.private.size
        out['weight_bytes'] += self.private.nbytes
        if len(self.ids):
            dual = np.linalg.solve(self.c @ self.c.T+REG*np.eye(len(self.c)), self.f[self.ids])
            error = max(float(np.max(np.abs(self.w-dual.T @ self.c))),
                        float(np.max(np.abs(self.private-np.sqrt(REG)*dual.T))))
        else:
            error = 0.
        if error > 1e-7 or not np.isfinite(error):
            raise ArithmeticError('Batch ridge mismatch')
        out['ridge_error'] = error
        return out
