"""Maintain a single externally supervised E12 student across interactive requests."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from typing import Callable

import numpy as np

from mqr.studies import tide_checkpoint
from mqr.studies.compose_coach import observe_moves
from mqr.studies.compose_student import sign, snapshot_query
from mqr.studies.relay_student import Query
from mqr.studies.stride_fold import GuardedEncoder
from mqr.studies.stride_student import Student
from mqr.studies.tide_student import Learner


class Coach:
    """Committed observations are independent of future teacher responses."""

    def __init__(self, parent: Student, root: str, event: np.ndarray, mode: str,
                 blob: bytes | None = None):
        self.root = root
        self.encoder = GuardedEncoder(parent.parent, event)
        if blob is None:
            self.student, self.records = Learner(parent, mode), []
        else:
            self.student, self.records = tide_checkpoint.load(blob, parent, root)
            if self.student.tracker.mode != mode:
                raise ValueError('Different policy in the saved student')
        self.window = self.pending = self.saved = None
        self.initial = len(self.records)
        old = parent.parent
        b = old.source.book
        self.prior = (b.base.paid+b.base.follow_paid+b.paid+old.source.paid
                      +sum(r['paid'] for r in old.ledger)+parent.paid)

    def status(self) -> dict:
        s = self.student
        return dict(paid=s.paid, cumulative=self.prior+s.paid, mode=s.tracker.mode,
                    lessons=len(s.ledger), learned=len(s.index), old=len(s.parent.codes),
                    window=s.j, staged=self.window is not None, outstanding=self.pending is not None,
                    compact=self.encoder.folded, drift=s.check(), saved=self.saved,
                    unsaved=len(self.records)-self.initial)

    def verify(self, witnesses: list, checks: list) -> dict:
        if self.window is not None or self.pending is not None:
            raise RuntimeError('Finish the current window')
        return self.encoder.verify([np.asarray(x) for x in witnesses], [np.asarray(x) for x in checks])

    def observe(self, histories: list, teach: bool = False) -> dict:
        if self.window is not None or self.pending is not None or (self.saved and teach):
            raise RuntimeError('Settle any previous action or resume the last file')
        if (type(teach) is not bool or not isinstance(histories, list) or not 1 <= len(histories) <= 32
                or (teach and len(histories) != 32)):
            raise ValueError('Need exactly 32 rows for learning, 1 to 32 for prediction')
        raw = np.asarray(histories)
        if raw.ndim != 2 or not 20 <= raw.shape[1] <= 44:
            raise ValueError('Use 20 to 44 moves per history')
        for i in range(0, len(raw), 16):
            observe_moves(self.encoder.event, histories[i:i+16], (4,))
        frame = self.encoder.encode(raw)
        self.window = frame, teach
        return dict(rows=len(raw), retained=frame.state_bytes, peak=frame.peak_bytes, rings=frame.dense)

    def ask(self, body: str, q: Query, render: Callable) -> dict:
        if self.window is None:
            raise RuntimeError('Observe histories first')
        frame, teach = self.window
        s = self.student
        q = snapshot_query(q, s.parent.parent.source.book.base.keys)
        if teach:
            # A failed render may not expose or consume the candidate.
            stage = deepcopy(s, {id(s.parent): s.parent})
            lottery = np.sort(np.random.default_rng([s.parent.parent.source.seed, 13211, len(self.records)])
                              .choice(32, 2, replace=False))
            score, ids = stage.offer(frame.bits, body, q, lottery)
            receipt = (body, q, frame.bits, lottery, sign(score), ids)
            token = token_hex(16)
            result = dict(render(score), requested=ids.tolist(), commitment=token)
            self.pending = token, stage, receipt
        else:
            result = dict(render(s.answer(frame, body, q)), requested=[])
        self.window = None
        return result

    def feedback(self, token: str, correct: list[bool]) -> dict:
        if self.pending is None or not isinstance(token, str) or token != self.pending[0]:
            raise ValueError('No matching unspent commitment')
        _, stage, args = self.pending
        record = tide_checkpoint.receipt(*args, correct)
        info = stage.feedback(correct)
        self.records.append(record)
        self.student, self.pending = stage, None
        return dict(window=info['window'], paid=len(correct), total=stage.paid,
                    decision=info.get('decision'))

    def publish(self, dest: Path) -> dict:
        if (self.pending is not None or self.window is not None or self.saved
                or len(self.records) == self.initial):
            raise RuntimeError('Settle new feedback before publication')
        blob = tide_checkpoint.dump(self.student, self.root, self.records)
        tide_checkpoint.write(dest, blob)
        self.saved = sha256(blob).hexdigest()
        self.initial = len(self.records)
        return self.status()
