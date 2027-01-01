"""A cumulative E13 student with reusable symmetric tables and protected language keys."""
from __future__ import annotations

from copy import copy, deepcopy

import numpy as np

from mqr.studies.compose_student import sign, snapshot_query
from mqr.studies.harbor_rule import TABLES, Context, Trial, parts, rotation
from mqr.studies.relay_language import lexemes
from mqr.studies.relay_student import Query
from mqr.studies.stride_student import PAIRS
from mqr.studies.tide_filter import TRI
from mqr.studies.tide_student import Learner, names, decode


def target(code: int) -> np.ndarray:
    col, op, direction = parts(code)
    row = np.zeros(24)
    row[TRI[col]] = 1.
    row[20] = direction
    row[21:] = TABLES[op, :3]
    return row


def identify(z: np.ndarray) -> int:
    j = int(np.argmax(z[TRI].sum(1)))
    f = int(np.argmax(TABLES[:, :3] @ z[21:]))
    return (7*j+f+1)*(1 if z[20] >= 0 else -1)


def project(q: np.ndarray, w: np.ndarray, rows: np.ndarray,
            y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two passes remove old coordinates, then solve the two new constraints by thin QR."""
    if q.shape[1]+2 > len(q):
        raise ValueError('Capacity exhausted')
    a = rows.T.copy()
    for _ in range(2):
        a -= q @ (q.T @ a)
    basis, r = np.linalg.qr(a, mode='reduced')
    if np.linalg.svd(r, compute_uv=False)[-1]**2 < 1.e-10:
        raise ValueError('Dependent query pair')
    step = np.linalg.solve(r.T, y-rows @ w.T).T @ basis.T
    if not np.isfinite(step).all():
        raise ArithmeticError('Invalid update')
    return step, np.column_stack((q, basis))


class Student:
    """Protected E12 parent plus learned council bindings. Only one unresolved question at a time."""

    def __init__(self, parent: Learner, mode: str):
        if parent.current or parent.pending:
            raise ValueError('Expected a settled E12 student')
        self.parent = parent
        self.context = Context(mode, parent.tracker.fast, parent.tracker.mass)
        self.c = parent.c.copy()
        self.w = np.pad(parent.w, ((0, 3), (0, 0)))
        self.expected = np.pad(parent.expected, ((0, 0), (0, 3)))
        self.q = np.linalg.qr(self.c.T, mode='reduced')[0]
        self.paid = 0
        self.ledger: dict[tuple, dict] = {}
        self.index: dict[tuple, int] = {}
        self.prompts: list[Query] = []
        self.current = self.pending = self.trial = None
        self.check()

    def fork(self) -> Student:
        if self.current is not None:
            raise RuntimeError('Busy student')
        out = copy(self)
        out.ledger, out.index = self.ledger.copy(), self.index.copy()
        out.context = deepcopy(self.context)
        out.prompts = []
        return out

    def check(self) -> float:
        err = np.max(np.abs(self.c @ self.w.T-self.expected), initial=0.)
        if not np.isfinite(err) or err > 1.e-8:
            raise ArithmeticError('Protection failed')
        return float(err)

    def read(self, key: tuple, q: Query) -> int:
        if key not in self.index:
            return 0
        i = self.index[key]
        i += int(np.linalg.norm(self.c[i+1, 1:]-q.cue) < 1.e-6)
        return identify(self.w @ self.c[i])

    def previous(self) -> Learner:
        """Expose the original decoding interface on the same updated matrix."""
        old = copy(self.parent)
        old.w = self.w[:21]
        old.c = self.c[:len(self.parent.c)]
        return old

    def answer(self, frame, body: str, query: Query) -> np.ndarray:
        if 'council' not in lexemes(body):
            return self.previous().answer(frame, body, query)
        q = self.query(query)
        key = names(body)
        if len(key) != 3:
            raise ValueError('Expected exactly three names')
        return q.bias+rotation(frame.bits, self.read(key, q))

    def query(self, q: Query) -> Query:
        q = snapshot_query(q, self.parent.parent.parent.source.book.base.keys)
        if abs(q.bias) >= 1:
            raise ValueError('Native bias too large')
        return q

    def offer(self, bits: np.ndarray, body: str, query: Query,
              lottery: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Commit 32 decisions and the zero or two purchased row numbers before settlement."""
        key = names(body)
        if (self.pending is not None or 'council' not in lexemes(body) or len(key) != 3
                or key in self.ledger or self.current is not None and key != self.current):
            raise ValueError('Wrong question or unspent commitment')
        q = self.query(query)
        t = self.trial or Trial(self.context, self.parent.preferred[list(key)])
        if t.window in (0,8):
            if t.window and np.linalg.norm(q.cue-self.prompts[0].cue) <= 1.e-6:
                raise ValueError('Independent audit wording required')
        else:
            old = self.prompts[-1]
            if (not np.array_equal(old.cue, q.cue) or old.bias != q.bias or old.scale != q.scale):
                raise ValueError('Changed prompt inside a phase')
        out, ids = t.offer(bits, lottery)
        if t.window in (0,8):
            self.prompts.append(q)
        self.current, self.trial = key, t
        action = q.bias+out
        self.pending = (sign(action[ids]), q.bias)
        return action, ids

    def feedback(self, verdicts: list[bool]) -> dict:
        """Only the requested binary verdicts are payable and usable."""
        if self.pending is None:
            raise ValueError('No outstanding decisions')
        a, bias = self.pending
        if (not isinstance(verdicts, list) or len(verdicts) != len(a)
                or not all(type(v) is bool for v in verdicts)):
            raise ValueError('Expected a Boolean verdict per requested action')
        t = self.trial
        t.settle(np.where(verdicts, a, -a), a, bias)
        self.pending = None
        self.paid += len(a)
        if t.window == 8:
            self.context.update(t)
        out = dict(n=t.n, m=t.m, code=t.code, window=t.window, confidence=t.confidence,
                   coverage=t.coverage)
        if t.window == 12:
            decision = self._release()
            self.ledger[self.current] = decision
            self.current = self.trial = None
            self.prompts = []
            out['decision'] = deepcopy(decision)
        return out

    def _release(self) -> dict:
        t, reasons, step = self.trial, [], 0.
        if 8*t.train_hits < 7*t.n:
            reasons.append('train')
        if t.hits <= t.base or not (t.done or t.m == 8 and t.hits >= 7):
            reasons.append('monitor')
        if not reasons:
            rows = np.stack([np.r_[1., q.cue] for q in self.prompts])
            labels = np.stack([target(t.code)]*2)
            try:
                delta, basis = project(self.q, self.w, rows, labels)
                c = np.vstack((self.c, rows))
                y = np.vstack((self.expected, labels))
                w = self.w+delta
                if (np.max(np.abs(self.c @ delta.T), initial=0.) > 1.e-8
                        or not np.allclose(c @ w.T, y, atol=1.e-8, rtol=0)):
                    raise ArithmeticError('Drift')
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                reasons.append('protection')
            else:
                self.index[self.current] = len(self.c)
                self.c, self.w, self.expected, self.q = c, w, y, basis
                step = float(np.linalg.norm(delta))
        return dict(code=0 if reasons else t.code, paid=t.n+t.m, train=t.train_hits,
                    monitor=t.hits, base=t.base, gap=t.gap(), step=step, reasons=reasons,
                    drift=self.check())


def verify(s: Student) -> None:
    """Re-decode all released two-name, product and council commitments."""
    s.check()
    p = s.parent
    predicted = s.c @ s.w.T
    for j, code in enumerate(p.parent.codes):
        if any(decode(row[:21], PAIRS) != code for row in predicted[2*j:2*j+2]):
            raise ArithmeticError('E11 decode changed')
    for k, j in p.index.items():
        if any(decode(row[:21], TRI) != p.ledger[k]['code'] for row in predicted[2*j:2*j+2]):
            raise ArithmeticError('E12 decode changed')
    for k, j in s.index.items():
        if any(identify(row) != s.ledger[k]['code'] for row in predicted[j:j+2]):
            raise ArithmeticError('E13 decode changed')
