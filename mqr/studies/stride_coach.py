"""E11. Interleaved late questions, external binary feedback and replayable updates."""
from __future__ import annotations

from copy import copy, deepcopy
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from typing import Callable

import numpy as np

from mqr.studies import stride_checkpoint as checkpoint
from mqr.studies.compose_coach import observe_moves
from mqr.studies.compose_student import snapshot_query
from mqr.studies.orbit_student import Orbit
from mqr.studies.relay_student import Query
from mqr.studies.stride_state import Encoder
from mqr.studies.stride_student import Student, key, products, value


class Coach:
    """One E10 parent, one ledger and at most one unsettled window."""

    def __init__(self, parent: Orbit, digest: str, event: np.ndarray, mode: str,
                 blob: bytes | None = None):
        self.encoder = Encoder(parent, event)
        self.digest = digest
        if blob is None:
            self.student, self.records = Student(parent, mode), []
        else:
            self.student, self.records = checkpoint.load(blob, parent, digest)
            if mode != self.student.mode:
                raise ValueError('Resume using the original transfer policy')
        self.initial = len(self.records)
        self.window = self.pending = self.saved = None

    def status(self) -> dict:
        s = self.student
        b = s.parent.source.book
        prior = (b.base.paid+b.base.follow_paid+b.paid+s.parent.source.paid+
                 sum(r['paid'] for r in s.parent.ledger))
        return dict(mode=s.mode, paid=s.paid, cumulative=prior+s.paid,
                    decisions=len(s.ledger), registered=len(s.codes),
                    in_progress=len(s.attempts), windows=len(self.records),
                    stored=sorted(s.stored), awake=sorted(s.awake),
                    compact=bool(getattr(self.encoder, 'folded', False)),
                    staged=self.window is not None, outstanding=self.pending is not None,
                    unsaved=len(self.records)-self.initial, saved=self.saved)

    def observe(self, histories: list, teach: bool = False) -> dict:
        """Validate 1..32 legal rows first. The query is deliberately absent."""
        if self.window is not None or self.pending is not None or (teach and self.saved):
            raise RuntimeError('Settle the open window or resume from the latest file')
        if (type(teach) is not bool or not isinstance(histories, list)
                or not 1 <= len(histories) <= 32 or (teach and len(histories) != 32)):
            raise ValueError('One to 32 histories for serving or exactly 32 for learning')
        moves = np.asarray(histories)
        if moves.ndim != 2 or not 20 <= moves.shape[1] <= 44:
            raise ValueError('Use the same length between 20 and 44 on each row')
        for start in range(0, len(histories), 16):
            observe_moves(self.encoder.event, histories[start:start+16], (4,))
        slots = tuple(range(5)) if teach else tuple(sorted(self.student.stored))
        frame = self.encoder.encode(moves, slots)
        self.window = frame, teach
        return dict(rows=len(moves), retained=frame.state_bytes, peak=frame.peak_bytes,
                    rings=frame.dense, write=list(slots))

    def ask(self, body: str, q: Query, render: Callable) -> dict:
        if self.window is None:
            raise RuntimeError('Observe histories first')
        frame, teach = self.window
        s = self.student
        q = snapshot_query(q, s.parent.source.book.base.keys)
        if not teach:
            reply = dict(render(s.answer(frame, body, q)), requested=[])
        else:
            # Isolate proposal state until the native output has really been rendered.
            staged = copy(s)
            staged.attempts = deepcopy(s.attempts)
            pair = key(body)
            trial = staged.attempts.get(pair)
            code = trial.code if trial else 0
            lottery = np.sort(np.random.default_rng([s.parent.source.seed, 11391, len(self.records)])
                              .choice(32, 2, replace=False))
            actions, ids = staged.offer(frame.bits, body, q, lottery)
            scores = q.bias+value(products(frame.bits), code)
            if not np.array_equal(actions > 0, scores >= 0):
                raise ArithmeticError('Attempted to change a committed action')
            token = token_hex(16)
            reply = dict(render(scores), requested=ids.tolist(), commitment=token)
            self.pending = token, staged, (body, q, frame.bits, lottery, actions, ids)
        self.window = None
        return reply

    def feedback(self, token: str, correct: list[bool]) -> dict:
        """Settle exactly the requested verdicts. Zero-purchase trials still need acknowledgement."""
        if self.pending is None or not isinstance(token, str) or token != self.pending[0]:
            raise ValueError('No matching committed action')
        _, staged, args = self.pending
        if (not isinstance(correct, list) or not all(type(c) is bool for c in correct)
                or len(correct) != len(args[-1])):
            raise ValueError('One Boolean verdict per requested row')
        record = checkpoint.receipt(*args, correct)
        # fork() is restricted to settled courses. Here we also copy partial courses.
        trial = deepcopy(staged, {id(staged.parent): staged.parent})
        info = trial.feedback(correct)
        self.student, self.pending = trial, None
        self.records.append(record)
        return dict(window=info['window'], paid=len(correct), total=trial.paid,
                    decision=info.get('decision'))

    def publish(self, dest: Path) -> dict:
        if (self.saved or self.window is not None or self.pending is not None
                or self.initial == len(self.records)):
            raise RuntimeError('Settle new observations before publishing')
        blob = checkpoint.dump(self.student, self.digest, self.records)
        other, _ = checkpoint.load(blob, self.student.parent, self.digest)
        if (not np.allclose(other.w, self.student.w, atol=1e-8, rtol=0)
                or other.codes != self.student.codes or other.paid != self.student.paid
                or other.attempts.keys() != self.student.attempts.keys()):
            raise ArithmeticError('Learner reconstruction failed')
        checkpoint.write(dest, blob)
        self.saved = sha256(blob).hexdigest()
        self.initial = len(self.records)
        return self.status()
