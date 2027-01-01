"""E11. Online composition from visible word pairs and paid binary verdicts."""
from __future__ import annotations

from copy import copy, deepcopy
from itertools import combinations

import numpy as np

from mqr.studies.compose_student import sign, snapshot_query
from mqr.studies.factor_student import orthogonal_fit
from mqr.studies.relay_language import lexemes
from mqr.studies.relay_student import Query
from mqr.studies.stride_language import NAMES

ARMS = ('reset', 'pool', 'misalign', 'factor', 'qwen')
WORDS = tuple(w.lower() for w in NAMES)
PAIRS = np.array([(i, j) for i, j in combinations(range(20), 2) if i//4 != j//4])
LEFT, RIGHT = PAIRS.T
K = len(PAIRS)
INCIDENCE = np.eye(20)[LEFT]+np.eye(20)[RIGHT]
TARGET = np.column_stack((INCIDENCE, np.ones(K)))
LOG_ODDS = np.log(49.)


def key(body: str) -> tuple[int, int] | None:
    """Two overt names only. No target dictionary or schedule."""
    if not isinstance(body, str) or not body.strip():
        raise ValueError('Expected a visible question')
    terms = set(lexemes(body))
    ids = tuple(j for j, name in enumerate(WORDS) if name in terms)
    return ids if len(ids) == 2 else None


def products(bits: np.ndarray) -> np.ndarray:
    """Four signed old predictions per interval. A missing interval has zero entries."""
    if (not isinstance(bits, np.ndarray) or bits.dtype.kind not in 'if'
            or bits.ndim != 3 or bits.shape[1:] != (5, 4) or not np.isin(bits, (-1, 0, 1)).all()):
        raise ValueError('Expected [N,5,4] atomic predictions')
    x = bits.reshape(len(bits), 20).astype(np.int8)
    return x[:, LEFT]*x[:, RIGHT]


def code_row(code: int) -> np.ndarray:
    row = TARGET[abs(code)-1].copy()
    row[-1] = np.sign(code)
    return row


def required(code: int) -> set[int]:
    return set((PAIRS[abs(code)-1]//4).tolist()) if code else set()


def value(x: np.ndarray, code: int) -> np.ndarray:
    if not code:
        return np.zeros(len(x), dtype=int)
    v = x[:, abs(code)-1]
    if (v == 0).any():
        raise ValueError('A required history was never written')
    return v if code > 0 else -v


def normalized(logits: np.ndarray) -> np.ndarray:
    p = np.exp(logits-np.max(logits, axis=-1, keepdims=True))
    return p/p.sum(-1, keepdims=True)


def structure(mode: str, pair: tuple[int, int], cue: np.ndarray, c: np.ndarray,
              counts: np.ndarray, codes: list[int]) -> np.ndarray:
    """Distribution over unsigned products. The sign remains unknown in every arm."""
    if mode == 'reset' or not codes:
        return np.full(K, 1/K)
    if mode == 'qwen':
        q = c[::2, 1:]
        mean = q.mean(0)
        z = q-mean
        targets = INCIDENCE[np.abs(codes)-1]
        center = targets.mean(0)
        dual = np.linalg.solve(z @ z.T+.001*np.eye(len(z)), targets-center)
        score = center+(cue-mean) @ z.T @ dual
        p = normalized(8*(score[LEFT]+score[RIGHT]))
    elif mode == 'pool':
        freq = 1.+counts.sum(0)*.5
        p = freq[LEFT]*freq[RIGHT]
    else:
        idx = np.array(pair)
        if mode == 'misalign':
            idx = (idx+3) % len(WORDS)
        a, b = .98*normalized(np.log(12.)*counts[idx])+.02/20
        p = a[LEFT]*b[RIGHT]+a[RIGHT]*b[LEFT]
    return .95*p/p.sum()+.05/K


class Candidate:
    """No policy update on the four independent confirmation windows."""

    def __init__(self, q: Query, prior: np.ndarray):
        self.prompts = [q]
        self.log_prior = np.log(prior)
        self.corr = np.zeros(K, dtype=int)
        self.code = self.j = self.n = self.correct = self.frozen = self.other = 0
        self.local = 0
        self.stop = False
        self.confidence = 0.

    def settle(self, x: np.ndarray, y: np.ndarray, stored: set[int], bias: float) -> None:
        if self.j < 8:
            if len(y):
                self.n += len(y)
                self.corr += y @ x
                # For each product the best sign agrees on (n+|corr|)/2 rows.
                z = .5*LOG_ODDS*self.corr
                weights = normalized(np.stack([self.log_prior+z, self.log_prior-z]).ravel())
                scores = weights.reshape(2, K).max(0)
                i = int(scores.argmax())
                self.code = (i+1)*(1 if self.corr[i] >= 0 else -1)
                self.confidence = float(scores[i])
                self.stop = self.confidence >= .90 and 4*(self.n-abs(self.corr[i])) <= self.n
            if self.j == 7:
                allowed = np.isin(PAIRS//4, list(stored)).all(1)
                winner = int(np.argmax(np.where(allowed, self.log_prior+.5*LOG_ODDS*np.abs(self.corr), -np.inf)))
                self.local = (winner+1)*(1 if self.corr[winner] >= 0 else -1)
        else:
            self.correct += int((value(x, self.code) == y).sum())
            self.other += int((value(x, self.local) == y).sum())
            self.frozen += int(((bias >= 0) == (y > 0)).sum())
        self.j += 1


class Student:
    """An independent, protected readout on top of the frozen E10 student."""

    def __init__(self, parent, mode: str):
        if (mode not in ARMS or parent.busy or not parent.folded
                or parent.stored != {0, 1, 2}):
            raise ValueError('A settled E10 student with three slots is required')
        self.parent, self.mode = parent, mode
        self.w = np.zeros((21, parent.w.shape[1]))
        self.c = np.empty((0, parent.w.shape[1]))
        self.counts = np.zeros((len(WORDS), 20), dtype=int)
        self.codes: list[int] = []
        self.bindings: dict[tuple, int] = {}
        self.attempts: dict[tuple, Candidate] = {}
        self.ledger: dict[tuple, dict] = {}
        self.stored, self.awake = parent.stored.copy(), parent.stored.copy()
        self.pending = None
        self.paid = 0

    def fork(self) -> Student:
        """Independent continuation at an all-settled boundary. No mutation of the parent."""
        if self.pending or self.attempts:
            raise RuntimeError('Finish all live transactions first')
        child = copy(self)
        child.bindings = self.bindings.copy()
        child.ledger = deepcopy(self.ledger)
        child.codes = self.codes.copy()
        child.attempts = {}
        child.stored, child.awake = self.stored.copy(), self.awake.copy()
        child.w, child.c, child.counts = self.w.copy(), self.c.copy(), self.counts.copy()
        return child

    def check(self) -> float:
        if not self.codes:
            return 0.
        targets = np.repeat(np.stack([code_row(c) for c in self.codes]), 2, axis=0)
        err = float(np.max(np.abs(self.c @ self.w.T-targets)))
        if not np.isfinite(err) or err > 1e-8 or any(not required(c) <= self.stored for c in self.codes):
            raise ArithmeticError('Protected wording or write path changed')
        return err

    def read(self, pair: tuple[int, int], q: Query) -> int:
        """Read the learned projection. Unseen rewordings need the two registered names."""
        loc = self.bindings.get(pair)
        if loc is None:
            return 0
        row = np.r_[1., q.cue]
        if np.linalg.norm(row-self.c[2*loc+1]) < 1.e-6:
            ref = self.c[2*loc+1]
        else:
            ref = self.c[2*loc]
        out = self.w @ ref
        y = out[:20]
        i = int((y[LEFT]+y[RIGHT]).argmax())
        return (i+1)*(1 if out[-1] > 0 else -1)

    def answer(self, frame, body: str, q: Query) -> np.ndarray:
        """A published name pair is served from the E11 bank, all old questions from E10."""
        q = snapshot_query(q, self.parent.source.book.base.keys)
        pair = key(body)
        if pair is None:
            return self.parent.respond(frame.old, q, body)
        return q.bias+value(products(frame.bits), self.read(pair, q))

    def offer(self, bits: np.ndarray, body: str, q: Query, lottery: np.ndarray) -> tuple:
        """Commit an interleaved 32-row observation and choose zero or two rows for verdicts."""
        pair = key(body)
        if (self.pending is not None or pair is None or pair in self.ledger
                or not isinstance(bits, np.ndarray) or bits.shape != (32, 5, 4)
                or bits.dtype.kind not in 'if' or not np.all(np.abs(bits) == 1)
                or not isinstance(lottery, np.ndarray) or lottery.shape != (2,) or lottery.dtype.kind not in 'iu'
                or lottery.min() < 0 or lottery.max() >= 32 or lottery[0] >= lottery[1]):
            raise ValueError('Need an open, named window with two distinct ordered lottery rows')
        q = snapshot_query(q, self.parent.source.book.base.keys)
        if abs(q.bias) >= 1.:
            raise ValueError('Native question bias exceeds the intervention range')
        x = products(bits)
        if pair not in self.attempts:
            p = structure(self.mode, pair, q.cue, self.c, self.counts, self.codes)
            self.attempts[pair] = Candidate(q, p)
        t = self.attempts[pair]
        if t.j == 8:
            if np.linalg.norm(q.cue-t.prompts[0].cue) < 1e-6:
                raise ValueError('Expected a separate confirmation wording')
            t.prompts.append(q)
        elif (not np.array_equal(t.prompts[-1].cue, q.cue) or q.bias != t.prompts[-1].bias
              or q.scale != t.prompts[-1].scale):
            raise ValueError('A wording changed inside a training or confirmation phase')
        ids = lottery[:0] if t.j < 8 and t.stop else lottery
        a = sign(q.bias+value(x, t.code))
        self.pending = (pair, x[ids], a[ids], q.bias)
        return a, ids.copy()

    def feedback(self, correct: list[bool]) -> dict:
        if self.pending is None:
            raise RuntimeError('Missing committed action')
        pair, x, a, bias = self.pending
        if (not isinstance(correct, list) or len(correct) != len(a)
                or not all(type(v) is bool for v in correct)):
            raise ValueError('One Boolean verdict per purchase')
        y = np.where(correct, a, -a)
        t = self.attempts[pair]
        t.settle(x, y, self.stored, bias)
        self.paid += len(y)
        self.pending = None
        row = dict(code=t.code, confidence=t.confidence, n=t.n, window=t.j)
        if t.j == 12:
            info = self._release(pair, t)
            self.ledger[pair] = info
            del self.attempts[pair]
            row['decision'] = deepcopy(info)
        return row

    def _release(self, pair: tuple[int, int], t: Candidate) -> dict:
        n = t.n
        train = int((n+abs(t.corr[abs(t.code)-1]))//2)
        slots = required(t.code)
        add = sorted(slots-self.stored)
        wake = sorted((slots & self.stored)-self.awake)
        reasons = []
        if train*8 < n*7:
            reasons.append('fit')
        if t.correct < 7 or t.correct <= t.frozen:
            reasons.append('monitor')
        if add and t.correct <= t.other:
            reasons.append('incumbent')
        step = 0.
        if not reasons:
            rows = np.stack([np.r_[1., q.cue] for q in t.prompts])
            targets = np.stack([code_row(t.code)]*2)
            try:
                delta = orthogonal_fit(self.w, self.c, rows, targets)
                candidate = self.w+delta
                keys = np.vstack((self.c, rows))
                old = np.repeat(np.array([code_row(k) for k in self.codes]).reshape(-1, 21), 2, axis=0)
                if not np.allclose(keys @ candidate.T, np.vstack((old, targets)), atol=1.e-8, rtol=0):
                    raise ArithmeticError('Finite update failed')
            except (ArithmeticError, np.linalg.LinAlgError, ValueError):
                reasons.append('protection')
            else:
                self.w, self.c = candidate, keys
                self.bindings[pair] = len(self.codes)
                self.codes.append(t.code)
                self.counts[list(pair)] += INCIDENCE[abs(t.code)-1].astype(int)
                self.stored.update(slots)
                self.awake = slots
                step = float(np.linalg.norm(delta))
        action = 'freeze' if reasons else ('expand' if add else 'wake' if wake else 'reuse')
        return dict(action=action, reasons=reasons, paid=n+8, train=train, hit=t.correct, local=t.other,
                    frozen=t.frozen, code=0 if reasons else t.code, proposal=t.code, step=step,
                    stored=sorted(self.stored), drift=self.check())
