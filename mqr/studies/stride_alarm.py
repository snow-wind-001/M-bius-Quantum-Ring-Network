"""Cross-question alarm using just the first two paid verdicts for each new pair."""
from __future__ import annotations

import numpy as np

from mqr.studies.stride_student import Candidate, K, LOG_ODDS, Student, key, normalized, structure


def flatten(t: Candidate) -> None:
    """Reweight signed sufficient statistics, leaving commitments and receipts intact."""
    if t.n != 2 or not 1 <= t.j < 8:
        raise ValueError('Only once-purchased live teaching candidates')
    t.log_prior = np.log(np.full(K, 1/K))
    z = .5*LOG_ODDS*t.corr
    mass = normalized(np.r_[t.log_prior+z, t.log_prior-z]).reshape(2, K).max(0)
    i = int(mass.argmax())
    t.code = (i+1)*(1 if t.corr[i] >= 0 else -1)
    t.confidence = float(mass[i])
    t.stop = False


class Alarm:
    """Attach at a settled boundary. Ledger and decisions remain on the wrapped student."""

    def __init__(self, student: Student):
        if student.mode != 'qwen' or student.attempts or student.pending:
            raise ValueError('Start with a settled qwen student')
        self.student = student
        self.start = student.paid
        self.locked = None
        self.history: list[dict] = []
        self.trigger = 0
        self.active = False
        self.reopened = 0

    def offer(self, bits, body, q, lottery) -> tuple:
        s = self.student
        if s.pending is not None:
            raise RuntimeError('Settle the committed actions first')
        if self.trigger and not self.active:
            for t in s.attempts.values():
                if t.n == 2 and t.j < 8:
                    self.reopened += int(t.stop)
                    flatten(t)
            s.mode = 'reset'
            self.active = True
        pair = key(body)
        first = pair is not None and pair not in s.attempts
        if first:
            prior = structure('qwen', pair, q.cue, s.c, s.counts, s.codes)
        actions, ids = s.offer(bits, body, q, lottery)
        if first:
            idx = int(prior.argmax())
            predicted = s.pending[1][:, idx]
            self.locked = (pair, idx+1, int(predicted[0]*predicted[1]))
        return actions, ids

    def feedback(self, correct: list[bool]) -> dict:
        s = self.student
        pending = s.pending
        row = s.feedback(correct)
        if self.locked is not None:
            pair, proposal, prediction = self.locked
            a = pending[2]
            y = np.where(correct, a, -a)
            observed = int(y[0]*y[1])
            self.history.append(dict(pair=list(pair), proposal=proposal, predicted=prediction,
                                     observed=observed, conflict=observed != prediction))
            self.history = self.history[-8:]
            if not self.trigger and sum(t['conflict'] for t in self.history) >= 2:
                self.trigger = s.paid-self.start
            self.locked = None
        return row
