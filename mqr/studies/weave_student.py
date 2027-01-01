"""E9. Learn a positive definite update metric from actual old action verdicts."""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from mqr.studies.compose_student import sign, snapshot_query
from mqr.studies.factor_student import Book, orthogonal_fit
from mqr.studies.relay_student import Query

MODES = ('fixed', 'identity', 'shuffle', 'moment', 'active', 'active_plain', 'watch')
ADAPTIVE = ('active', 'active_plain', 'watch')
ORDER = 16
RIDGE = .05
DORMANT = .10


def geometry(same: np.ndarray, different: np.ndarray, mode: str,
             permutation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """16x16 matched and mismatched votes from paid, non-tied rows only."""
    if mode not in MODES:
        raise ValueError('Unknown evidence policy')
    odds = same*np.log(1.90) + different*np.log(.10) - np.log(15.)
    score = 1/(1+np.exp(-np.clip(odds, -50., 50.)))
    edges = np.where(score >= .5, score**2, 0.)
    np.fill_diagonal(edges, 0.)
    eye = np.eye(ORDER)
    if mode in ('identity', 'active_plain'):
        m = eye
    elif mode == 'moment':
        # Each task with signed observations v adds vv' including zeros for ties.
        m = eye + same.astype(float)-different
    else:
        m = eye + 9*(edges + np.diag(edges.sum(1)))
        if mode == 'shuffle':
            m = m[np.ix_(permutation, permutation)]
    d = np.sqrt(np.diag(m))
    return m/np.outer(d, d), edges


def solve(metric: np.ndarray, counts: np.ndarray, votes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ridge solution and residual covariance for repeated observations in 16 cells."""
    ix = np.flatnonzero(counts)
    if not len(ix):
        return np.zeros(ORDER), metric.copy()
    block = metric[np.ix_(ix, ix)] + np.diag(RIDGE/counts[ix])
    gain = np.linalg.solve(block, metric[ix]).T
    return gain @ (votes[ix]/counts[ix]), metric - gain @ metric[ix]


def choose(cells: np.ndarray, cov: np.ndarray, order: np.ndarray, stop: bool) -> np.ndarray:
    """Up to four greedy variance queries with a pre-drawn tie order."""
    rows = order.copy()
    mask = np.zeros(ORDER, dtype=bool)
    for _ in range(4):
        var = cov.diagonal()[cells[rows]]
        if stop and var.max() < .35:
            break
        row = int(rows[np.flatnonzero(var >= var.max()-1e-12)[0]])
        k = cells[row]
        mask[row] = True
        rows = rows[rows != row]
        cov = cov - np.outer(cov[:, k], cov[:, k])/(RIDGE+cov[k, k])
    return mask


def discretize(raw: np.ndarray) -> np.ndarray:
    """Commit a unit residual or leave the native bias alone on a weak prediction."""
    return np.where(np.abs(raw) >= DORMANT, sign(raw), 0)


class Memory:
    """Permanent E8 student, old credit counts and a protected 16 x (1+cue) map."""

    def __init__(self, book: Book, mode: str = 'active', seed: int = 0, capacity: int = 32):
        if (mode not in MODES or len(book.base.atoms) != 4 or type(seed) is not int
                or seed < 0 or type(capacity) is not int or capacity <= 0):
            raise ValueError('Need a four-skill book and valid continuation settings')
        self.book, self.mode, self.seed, self.capacity = book, mode, seed, capacity
        self.perm = np.random.default_rng([seed, 905]).permutation(ORDER)
        self.same = np.zeros((ORDER, ORDER), dtype=np.int64)
        self.different = np.zeros_like(self.same)
        self.w = np.zeros((ORDER, book.w.shape[1]))
        self.c = np.zeros((0, self.w.shape[1]))
        self.y = np.zeros((0, ORDER))
        self.receipts: list[dict] = []
        self.paid = 0

    def indices(self, state: np.ndarray) -> np.ndarray:
        """Only predictions of the four previously paid atomic skills are observable."""
        if (state.ndim != 3 or state.shape[1:] != (2, self.book.base.width)
                or not np.isfinite(state).all()):
            raise ValueError('Bad E8 ring observation')
        return (self.book.bits(state) > 0).astype(int) @ np.array([8, 4, 2, 1])

    def original(self, q: Query) -> bool:
        return self.book.base.retrieve(q)[1] or self.book._binding(np.r_[1., q.cue]) is not None

    def lookup(self, q: Query) -> np.ndarray:
        """Nearest declared expression selects an input, then use the shared matrix."""
        if not len(self.c):
            return np.zeros(ORDER)
        ix = np.argmax(self.c[:, 1:] @ q.cue)
        return np.rint(self.w @ self.c[ix])

    def score(self, state: np.ndarray, query: Query) -> np.ndarray:
        """No lesson index or task labels during inference."""
        q = snapshot_query(query, self.book.base.keys)
        if self.original(q):
            return self.book.score(state, q)
        return q.bias+self.lookup(q)[self.indices(state)]

    def check(self) -> float:
        err = float(np.abs(self.c @ self.w.T-self.y).max(initial=0.))
        if not np.isfinite(err) or err > 1e-8:
            raise ArithmeticError('An earlier query changed')
        return err

    def register(self, queries: tuple[Query, Query], answer: np.ndarray) -> tuple[str, float]:
        """Project an accepted lesson into the null space of the old keys."""
        if (len(queries) != 2 or answer.shape != (ORDER,)
                or not np.isin(answer, (-1,0,1)).all()):
            raise ValueError('Expected two expressions and one signed residual table')
        qs = [snapshot_query(q, self.book.base.keys) for q in queries]
        rows = np.stack([np.r_[1., q.cue] for q in qs])
        if (len(self.c) >= 2*self.capacity or any(self.original(q) for q in qs)
                or np.linalg.norm(rows[0]-rows[1]) < 1e-6
                or any(np.any(np.linalg.norm(self.c-r, axis=1) < 1e-6) for r in rows)):
            return 'freeze', 0.
        targets = np.stack([answer, answer])
        try:
            delta = orthogonal_fit(self.w, self.c, rows, targets)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return 'freeze', 0.
        w = self.w+delta
        c, y = np.vstack((self.c, rows)), np.vstack((self.y, targets))
        err = np.abs(c @ w.T-y).max()
        if not np.isfinite(err) or err > 1e-8:
            return 'freeze', 0.
        self.w, self.c, self.y = w, c, y
        return 'add', float(np.linalg.norm(delta))

    def cost(self) -> dict:
        return dict(weights=self.w.size, weights_bytes=self.w.nbytes,
                    evidence_bytes=self.same.nbytes+self.different.nbytes,
                    protected_bytes=self.c.nbytes+self.y.nbytes,
                    programs=len(self.c)//2, paid=self.paid)


class Lesson:
    """Six windows, one action commitment per window and no validation refit."""

    def __init__(self, memory: Memory):
        self.student = memory
        self.rng = np.random.default_rng([memory.seed, len(memory.receipts), 919])
        self.m, self.edges = geometry(memory.same, memory.different, memory.mode, memory.perm)
        self.reset = False
        self.pending = None
        self.rows: list[dict] = []
        self.first: Query | None = None
        self.counts = np.zeros(ORDER, dtype=int)
        self.votes = np.zeros(ORDER, dtype=int)
        self.value, self.cov = solve(self.m, self.counts, self.votes)
        self.result: dict | None = None

    def score(self, cells: np.ndarray, q: Query) -> np.ndarray:
        return q.bias+discretize(self.value)[cells]

    def action(self, cells: np.ndarray, query: Query) -> tuple[np.ndarray, np.ndarray]:
        """Commit all 16 choices before seeing any of their grades."""
        if self.pending is not None or self.result is not None:
            raise RuntimeError('Unsettled action or completed lesson')
        if (cells.shape != (ORDER,) or cells.dtype.kind not in 'iu'
                or cells.min() < 0 or cells.max() >= ORDER):
            raise ValueError('Expected 16 predicted indices')
        q = snapshot_query(query, self.student.book.base.keys)
        i = len(self.rows)
        if self.first is None:
            self.first = q
        elif (np.linalg.norm(q.cue-self.first.cue) < 1e-6) != (i < 5):
            raise ValueError('Use one expression for five windows, a new paraphrase for the last')
        order = self.rng.permutation(ORDER)
        if i >= 4:
            mask = order < 8
        else:
            adaptive = self.student.mode in ADAPTIVE
            # Fixed arms request exactly the same rows, even when their geometry differs.
            cov = self.cov if adaptive else np.diag(RIDGE/(RIDGE+self.counts))
            mask = choose(cells, cov, order, adaptive)
        margins = self.score(cells, q)
        self.pending = cells.copy(), q, mask.copy(), sign(margins)
        return margins, mask

    def feedback(self, correct: list[bool]) -> dict:
        if self.pending is None:
            raise RuntimeError('No outstanding requests')
        cells, q, mask, action = self.pending
        if (not isinstance(correct, list) or len(correct) != mask.sum()
                or any(type(b) is not bool for b in correct)):
            raise ValueError('One Boolean per requested row')
        labels = np.zeros(ORDER, dtype=int)
        labels[mask] = np.where(np.asarray(correct, dtype=bool), action[mask], -action[mask])
        count = self.counts+np.bincount(cells[mask], minlength=ORDER)
        votes = self.votes+np.bincount(cells, weights=labels, minlength=ORDER).astype(int)
        before = self.value.copy()
        clashes = int(np.triu((self.edges >= .8) & (np.outer(votes, votes) < 0), k=1).sum())
        final = len(self.rows) == 5
        if self.student.mode == 'watch' and clashes >= 2:
            self.reset = True
        if not final:
            m = np.eye(ORDER) if self.reset else self.m
            self.value, self.cov = solve(m, count, votes)
        record = dict(y=labels.tolist(), pred=cells.tolist(), a=action.tolist(), n=len(correct),
                      hits=sum(correct), step=float(np.linalg.norm(self.value-before)),
                      clashes=clashes, reset=self.reset)
        self.rows.append(deepcopy(record))
        self.pending = None
        self.student.paid += len(correct)
        if final:
            # Audit signs are incompatible with training the candidate for this lesson.
            teacher = self.student
            output = discretize(self.value)
            mistakes = int((self.counts.sum()-self.votes @ sign(output+self.first.bias))//2)
            op, step = 'freeze', 0.
            if sum(correct) >= 7 and 8*mistakes <= self.counts.sum():
                op, step = teacher.register((self.first, q), output)
            if self.reset:
                teacher.same.fill(0)
                teacher.different.fill(0)
            signs = np.sign(votes)
            product = np.outer(signs, signs)
            teacher.same += product > 0
            teacher.different += product < 0
            self.result = dict(action=op, paid=int(count.sum()), hits=sum(correct), errors=mistakes,
                               drift=teacher.check(), step=step, reset=self.reset,
                               witness=signs.tolist(), table=output.tolist())
            teacher.receipts.append(deepcopy(self.result))
        self.counts, self.votes = count, votes
        return record
