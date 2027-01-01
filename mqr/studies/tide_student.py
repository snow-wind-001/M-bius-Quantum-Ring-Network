"""E12. Extend the *same* protected E11 question map to three-way combinations."""
from __future__ import annotations

from copy import copy, deepcopy

import numpy as np

from mqr.studies.compose_student import sign, snapshot_query
from mqr.studies.factor_student import orthogonal_fit
from mqr.studies.relay_language import lexemes
from mqr.studies.relay_student import Query
from mqr.studies.stride_student import Student as Parent, WORDS, PAIRS, code_row
from mqr.studies.tide_filter import Tracker, TRI, products, value
from mqr.studies.tide_qr import fit as qr_fit


def names(body: str) -> tuple:
    if not isinstance(body, str) or not body.strip():
        raise ValueError('Need a visible question')
    tokens = set(lexemes(body))
    return tuple(j for j, w in enumerate(WORDS) if w in tokens)


def target(code: int) -> np.ndarray:
    v = np.zeros(21)
    v[TRI[abs(code)-1]] = 1.
    v[-1] = np.sign(code)
    return v


def decode(row: np.ndarray, atoms: np.ndarray) -> int:
    j = int(row[atoms].sum(1).argmax())
    return (j+1)*(1 if row[-1] >= 0 else -1)


class Learner:
    """One serial course, many prior commitments. No access to a teacher calendar."""

    def __init__(self, parent: Parent, mode: str):
        if parent.pending or parent.attempts or parent.stored != set(range(5)):
            raise ValueError('Need a settled E11 student with five write locations')
        self.parent = parent
        self.w, self.c = parent.w.copy(), parent.c.copy()
        self.expected = np.repeat(np.stack([code_row(v) for v in parent.codes]), 2, axis=0)
        self.offset = len(parent.codes)
        self.preferred = parent.counts.argmax(1)
        self.tracker = Tracker(mode)
        self.qr_from: int | None = None
        self.index: dict[tuple, int] = {}
        self.ledger: dict[tuple, dict] = {}
        self.paid = self.hits = self.base_hits = 0
        self.trial = self.pending = self.current = None
        self.prompts: list[Query] = []
        self.j = 0
        self.check()

    def enable_qr(self) -> None:
        """Retain prior decisions and switch the solver only for future lessons."""
        if self.pending or self.current:
            raise RuntimeError('Cannot switch projection in an unfinished exercise')
        if self.qr_from is None:
            self.qr_from = len(self.ledger)

    def fork(self, independent: bool = False) -> Learner:
        """Copy after settlement. Published arrays are replaced, never updated in place."""
        if self.current is not None or self.pending is not None:
            raise RuntimeError('Cannot fork in the middle of a lesson')
        b = copy(self)
        b.tracker = Tracker('independent') if independent else deepcopy(self.tracker)
        b.ledger, b.index = self.ledger.copy(), self.index.copy()
        b.prompts = []
        return b

    def check(self) -> float:
        err = float(np.max(np.abs(self.c @ self.w.T-self.expected), initial=0.))
        if not np.isfinite(err) or err > 1e-8:
            raise ArithmeticError('Protected question value drifted')
        return err

    def read(self, key: tuple, q: Query) -> int:
        """Route T/P to protected rows, H/U to the corresponding T, without cached program IDs."""
        pos = (self.parent.bindings if len(key) == 2 else self.index).get(key)
        if pos is None:
            return 0
        rows = self.c[2*pos:2*pos+2]
        ref = rows[int(np.linalg.norm(rows[1, 1:]-q.cue) < 1e-6)]
        return decode(self.w @ ref, PAIRS if len(key) == 2 else TRI)

    def answer(self, frame, body: str, q: Query) -> np.ndarray:
        q = snapshot_query(q, self.parent.parent.source.book.base.keys)
        key = names(body)
        if len(key) == 2:
            code = self.read(key, q)
            if not code:
                return np.full(len(frame.bits), q.bias)
            a, b = PAIRS[abs(code)-1]
            x = frame.bits.reshape(-1, 20)
            return q.bias+np.sign(code)*x[:, a]*x[:, b]
        if len(key) == 3:
            return q.bias+value(products(frame.bits), self.read(key, q))
        if len(key) > 3:
            raise ValueError('Ambiguous request with more than three code words')
        return self.parent.answer(frame, body, q)

    def offer(self, bits: np.ndarray, body: str, q: Query, lottery: np.ndarray) -> tuple:
        """Commit 32 predictions before any verdicts. Last four windows are monitor only."""
        if self.pending is not None:
            raise RuntimeError('Missing settlement')
        key = names(body)
        if (len(key) != 3 or key in self.ledger or (self.current is not None and key != self.current)
                or not isinstance(lottery, np.ndarray) or lottery.shape != (2,)
                or lottery.dtype.kind not in 'iu' or not 0 <= lottery[0] < lottery[1] < 32
                or not isinstance(bits, np.ndarray) or bits.shape != (32, 5, 4)
                or bits.dtype.kind not in 'if' or not np.all(np.abs(bits) == 1)):
            raise ValueError('Use a valid open triple, 32 signed histories and two distinct ordered rows')
        q = snapshot_query(q, self.parent.parent.source.book.base.keys)
        if abs(q.bias) >= 1.:
            raise ValueError('Question bias outside the supported range')
        if not self.j:
            self.trial = self.tracker.start(self.preferred[list(key)])
            self.current, self.prompts = key, [q]
        elif self.j == 8:
            if np.linalg.norm(self.prompts[0].cue-q.cue) < 1.e-6:
                raise ValueError('Need a separate confirmation wording')
            self.prompts.append(q)
        elif (not np.array_equal(self.prompts[-1].cue, q.cue)
              or self.prompts[-1].bias != q.bias or self.prompts[-1].scale != q.scale):
            raise ValueError('Wording changed in the middle of a phase')
        if self.j < 8:
            out, ids = self.trial.offer(bits, lottery)
        else:
            out, ids = value(products(bits), self.trial.code), lottery
        score = q.bias+out
        self.pending = (sign(score[ids]), q.bias)
        return score, ids.copy()

    def feedback(self, correct: list[bool]) -> dict:
        if self.pending is None:
            raise RuntimeError('Missing commitment')
        a, bias = self.pending
        if (not isinstance(correct, list) or len(correct) != len(a)
                or not all(type(c) is bool for c in correct)):
            raise ValueError('One Boolean verdict per requested action')
        labels = np.where(correct, a, -a)
        t = self.trial
        if self.j < 8:
            t.feedback(labels)
            if self.j == 7:
                self.tracker.finish(t)
        else:
            self.hits += sum(correct)
            self.base_hits += int(((bias >= 0) == (labels > 0)).sum())
        self.pending = None
        self.paid += len(labels)
        self.j += 1
        record = dict(n=t.n, code=t.code, confidence=t.confidence, window=self.j)
        if self.j == 12:
            decision = self._publish()
            self.ledger[self.current] = decision
            record['decision'] = deepcopy(decision)
            self.current = self.trial = None
            self.prompts = []
            self.j = self.hits = self.base_hits = 0
        return record

    def _publish(self) -> dict:
        t = self.trial
        reasons = []
        if 8*t.hits < 7*t.n:
            reasons.append('train')
        if self.hits < 7 or self.hits <= self.base_hits:
            reasons.append('monitor')
        step = 0.
        if not reasons:
            rows = np.stack([np.r_[1., q.cue] for q in self.prompts])
            labels = np.stack([target(t.code)]*2)
            try:
                fit = qr_fit if self.qr_from is not None and len(self.ledger) >= self.qr_from else orthogonal_fit
                delta = fit(self.w, self.c, rows, labels)
                w = self.w+delta
                c, expected = np.vstack((self.c, rows)), np.vstack((self.expected, labels))
                if not np.allclose(c @ w.T, expected, rtol=0, atol=1.e-8):
                    raise ArithmeticError('Old and new protected wordings failed')
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                reasons.append('protection')
            else:
                self.index[self.current] = len(self.c)//2
                self.c, self.w, self.expected = c, w, expected
                step = float(np.linalg.norm(delta))
        return dict(code=0 if reasons else t.code, monitor=self.hits, bias=self.base_hits,
                    train=t.hits, paid=t.n+8, step=step, drift=self.check(), reasons=reasons)
