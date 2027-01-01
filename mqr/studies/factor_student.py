"""E8. Causal question-to-program learning over protected E7 decisions."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

from mqr.studies.compose_student import (
    Student, boolean_basis, design, evaluate_tables, separating_rows, sign, snapshot_query,
)
from mqr.studies.relay_student import Query

MODES = ('factor', 'flat', 'frequency', 'shuffled', 'nearest')
FOURS = np.array(list(combinations(range(16), 4)))


@lru_cache(maxsize=48)
def designs(shape: tuple, raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """All 1,820 batch designs. Return unique column flags and partition pair counts."""
    x = np.frombuffer(raw, dtype=np.bool_).reshape(shape)
    code = (x[FOURS]*np.array([8, 4, 2, 1], dtype=np.int16)[None, :, None]).sum(1)
    codes = code + 16*np.arange(len(FOURS))[:, None]
    multiplicity = np.bincount(codes.ravel())[codes]
    isolated = (multiplicity == 1).astype(float)
    collisions = multiplicity.sum(1)
    isolated.flags.writeable = collisions.flags.writeable = False
    return isolated, collisions


def first_request(bits: np.ndarray, votes: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Maximize expected one-window identification under the pre-feedback distribution."""
    if (len(bits) != 16 or votes.shape != (16, len(mass)) or not len(mass)
            or not np.isfinite(mass).all() or np.min(mass) < 0 or not np.isclose(mass.sum(), 1)):
        raise ValueError('Invalid hypothesis mass or window')
    # Canonicalize by observed predictions only. No true bits or outcomes are available.
    order = np.lexsort(bits.T)
    high = votes[order] > 0
    isolated, collisions = designs(high.shape, high.tobytes())
    value = isolated @ mass
    best = np.flatnonzero(value >= value.max()-1e-12)
    pick = best[np.argmin(collisions[best])]
    return np.isin(np.arange(16), order[FOURS[pick]])


def factors(programs: np.ndarray) -> np.ndarray:
    """One-hot pair and one-hot truth table. All programs have squared norm two."""
    n = int(programs[:, 1].max())+1
    pairs = list(combinations(range(n), 2))
    x = np.zeros((len(programs), len(pairs)+16))
    for row, (i, j, table) in zip(x, programs):
        row[pairs.index((i, j))] = row[len(pairs)+table] = 1.
    return x


def orthogonal_fit(w: np.ndarray, c: np.ndarray, rows: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Minimum Frobenius increment D satisfying DC'=0 and (W+D)rows'=labels'."""
    z = rows.copy()
    if len(c):
        z -= np.linalg.solve(c @ c.T, c @ rows.T).T @ c
    gram = z @ z.T
    if np.linalg.eigvalsh(gram).min() < 1e-10:
        raise ValueError('Indistinguishable or already registered query')
    step = np.linalg.solve(gram, labels-rows @ w.T).T @ z
    if ((len(c) and np.max(np.abs(step @ c.T)) > 1e-8)
            or not np.allclose((w+step) @ rows.T, labels.T, rtol=0, atol=1e-8)):
        raise ArithmeticError('Orthogonal publication failed')
    return step


@dataclass
class Book:
    """Verified query bindings. The base is fixed after the first four lessons."""

    base: Student
    mode: str = 'factor'
    capacity: int = 20

    def __post_init__(self) -> None:
        if self.base.work is not None or self.mode not in MODES or self.capacity < 1:
            raise ValueError('Need a settled base and a valid policy')
        self.p = boolean_basis(len(self.base.atoms))
        if len(self.p) == 0 or not self.base.keys:
            raise ValueError('At least two usable old skills required')
        self.f = factors(self.p)
        self.c = np.zeros((0, 1+len(self.base.keys[0])))
        self.w = np.zeros((self.f.shape[1], self.c.shape[1]))
        self.ids = np.empty(0, dtype=int)
        self.receipts: list[dict] = []
        self.paid = 0

    def bits(self, state: np.ndarray) -> np.ndarray:
        return self.base.atom_bits(design(state))

    def _binding(self, row: np.ndarray) -> int | None:
        if len(self.c):
            matches = np.flatnonzero(np.sum((self.c-row)**2, axis=1) < 1e-12)
            if len(matches):
                return int(self.ids[matches[0]])
        return None

    def prior(self, q: Query) -> tuple[np.ndarray, int | None]:
        """For an unseen question score all programs without excluding any."""
        q = snapshot_query(q, self.base.keys)
        row = np.r_[1., q.cue]
        known = self._binding(row)
        if known is not None and self.mode != 'factor':
            return (np.arange(len(self.p)) == known).astype(float), known
        if not len(self.ids) or self.mode == 'flat':
            return np.full(len(self.p), 1/len(self.p)), None
        if self.mode == 'nearest':
            chosen = int(self.ids[np.argmax(self.c @ row)])
            value = self.f[chosen]
        elif self.mode == 'frequency':
            value = self.f[self.ids].mean(0)
        elif self.mode == 'shuffled':
            # Shift complete lessons on the correspondence side, never the deployed bindings.
            coefficients = np.linalg.solve(self.c @ self.c.T, self.c @ row)
            value = coefficients @ self.f[np.roll(self.ids, 2)]
        else:
            value = self.w @ row
        logits = self.f @ value
        mass = np.exp(6*(logits-logits.max()))
        return mass/mass.sum(), int(logits.argmax())

    def score(self, state: np.ndarray, q: Query) -> np.ndarray:
        """Deployed A/B margin. Keep the old primary router for an exact old key."""
        q = snapshot_query(q, self.base.keys)
        _, exact = self.base.retrieve(q)
        if exact:
            return self.base.score(design(state), q)
        _, k = self.prior(q)
        if k is None:
            return self.base.score(design(state), q)
        return q.bias+evaluate_tables(self.bits(state), self.p[k:k+1])[:, 0]

    def check(self) -> float:
        """Check every stored pair and operator under the actual accumulated update."""
        if not len(self.ids):
            return 0.
        estimate = self.c @ self.w.T
        error = float(np.max(np.abs(estimate-self.f[self.ids])))
        if (not np.isfinite(error) or error > 1e-8 or
                not np.array_equal(np.argmax(estimate @ self.f.T, axis=1), self.ids)):
            raise ArithmeticError('Protected old program changed')
        return error

    def _step(self, rows: np.ndarray, label: np.ndarray) -> np.ndarray:
        return orthogonal_fit(self.w, self.c, rows, label)

    def register(self, queries: tuple[Query, Query], index: int) -> tuple[str, float]:
        """Add a verified pair of cues transactionally. Lesson enforces the evidence gate."""
        if (len(queries) != 2 or not isinstance(index, (int, np.integer))
                or isinstance(index, bool) or not 0 <= index < len(self.p)):
            raise ValueError('Need two queries and a valid program index')
        queries = tuple(snapshot_query(q, self.base.keys) for q in queries)
        rows = np.stack([np.r_[1., q.cue] for q in queries])
        existing = [self._binding(row) for row in rows]
        if any(self.base.retrieve(q)[1] for q in queries):
            return 'protected', 0.
        if any(i is not None and i != index for i in existing):
            return 'protected', 0.
        if all(i is not None for i in existing):
            return 'reuse', 0.
        if len(self.ids)+2 > self.capacity*2:
            return 'capacity', 0.
        # Keep two independent rows per accepted lesson, including for the shuffle control.
        if any(i is not None for i in existing) or np.linalg.norm(rows[0]-rows[1]) < 1e-6:
            return 'duplicate', 0.
        label = self.f[[index, index]]
        try:
            step = self._step(rows, label)
        except (ValueError, np.linalg.LinAlgError):
            return 'dependent', 0.
        old = self.c, self.w, self.ids
        self.c = np.vstack((self.c, rows))
        self.ids = np.r_[self.ids, index, index]
        self.w = self.w+step
        try:
            self.check()
        except Exception:
            self.c, self.w, self.ids = old
            raise
        return ('bind' if index in old[2] else 'add'), float(np.linalg.norm(step))

    def cost(self) -> dict:
        return dict(programs=len(set(self.ids.tolist())), keys=len(self.ids),
                    matrix=self.w.size, weight_bytes=self.w.nbytes,
                    protected_bytes=self.c.nbytes+self.ids.nbytes, library=self.p.nbytes+self.f.nbytes,
                    primary=self.paid)


class Lesson:
    """Three identification windows followed by a fresh, one-shot validation."""

    def __init__(self, book: Book, seed: int):
        self.book = book
        self.rng = np.random.default_rng(seed)
        self.pending = None
        self.windows = []
        self.mistakes = np.zeros(len(book.p), dtype=int)
        self.n = 0
        self.candidate = None
        self.mass = None
        self.initial = None
        self.query = None
        self.result = None

    def score(self, state: np.ndarray, q: Query) -> np.ndarray:
        if self.candidate is None:
            return self.book.score(state, q)
        q = snapshot_query(q, self.book.base.keys)
        index = self.candidate
        return q.bias+evaluate_tables(self.book.bits(state), self.book.p[index:index+1])[:, 0]

    def action(self, state: np.ndarray, q: Query) -> tuple[np.ndarray, np.ndarray]:
        """Commit margins and a mask for a batch. Never inspect unpaid rewards."""
        j, book = len(self.windows), self.book
        if (j >= 4 or self.pending is not None or state.shape != (16, 2, book.base.width)
                or not np.isfinite(state).all()):
            raise ValueError('Need one fresh 16-row window')
        q = snapshot_query(q, book.base.keys)
        if j == 0:
            self.query = q
            self.mass, self.initial = book.prior(q)
        elif j < 3 and (not np.array_equal(q.cue, self.query.cue) or q.bias != self.query.bias):
            raise ValueError('Initial three queries should be identical')
        bits = book.bits(state)
        votes = evaluate_tables(bits, book.p)
        margin = self.score(state, q)
        tied = self.mistakes == self.mistakes.min()
        if j == 0:
            mask = first_request(bits, votes, self.mass)
        elif j == 1:
            mask = np.isin(np.arange(16), separating_rows(votes[:, tied]))
        elif j == 2:
            mask = np.full(16, tied.sum() > 1 or self.mistakes.min() > 0, dtype=bool)
        else:
            mask = self.rng.permutation(16) < 8
        self.pending = (votes[mask], sign(margin), mask.copy(), q)
        return margin, mask

    def feedback(self, correct: list[bool]) -> dict:
        """Consume Boolean verdicts in ascending requested-row order exactly once."""
        if self.pending is None:
            raise RuntimeError('Missing commitment')
        votes, choices, mask, q = self.pending
        if (not isinstance(correct, list) or len(correct) != mask.sum()
                or not all(type(v) is bool for v in correct)):
            raise ValueError('One Boolean reward per requested action')
        y = np.where(np.asarray(correct, dtype=bool), choices[mask], -choices[mask])
        self.pending = None
        j = len(self.windows)
        before = self.initial if j == 0 else self.candidate
        if j < 3:
            self.mistakes += np.sum(votes != y[:, None], axis=0)
            self.n += len(y)
            best = np.flatnonzero(self.mistakes == self.mistakes.min())
            self.candidate = int(best[self.mass[best].argmax()])
        targets = np.zeros(16, dtype=int)
        targets[mask] = y
        row = dict(n=len(y), hits=sum(correct), prior=before, next=self.candidate,
                   ties=int(np.sum(self.mistakes == self.mistakes.min())),
                   errors=int(self.mistakes.min()), labels=targets.tolist())
        self.windows.append(row)
        self.book.paid += len(y)
        if j == 3:
            verdict, step = 'freeze', 0.
            if row['ties'] == 1 and row['errors'] <= .125*self.n and row['hits'] >= 7:
                verdict, step = self.book.register((self.query, q), self.candidate)
            self.result = dict(action=verdict, step=step, index=self.candidate, n=self.n+8,
                               errors=row['errors'], ties=row['ties'], hits=row['hits'],
                               drift=self.book.check())
            self.book.receipts.append(self.result.copy())
        return row
