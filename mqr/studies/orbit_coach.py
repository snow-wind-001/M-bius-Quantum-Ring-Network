"""Late-query transaction with a durable parent and one externally supervised lesson."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from secrets import token_hex
from tempfile import NamedTemporaryFile
from typing import Callable

import numpy as np

from mqr.studies.compose_coach import observe_moves
from mqr.studies.orbit_checkpoint import receipt, restore, seal
from mqr.studies.orbit_state import Encoder
from mqr.studies.orbit_student import Orbit, Trial, TERMS, USES, residual, features
from mqr.studies.relay_student import Query
from mqr.studies.weave_named import Named
from mqr.studies.weave_coach import _sync_directory


class Coach:
    """Stage an observation before the question. Never retain trajectories in a new receipt."""

    def __init__(self, source: Named, source_id: str, event: np.ndarray, blob: bytes | None = None):
        self.encoder = Encoder(source.book, event)
        self.source_id = source_id
        self.student = Orbit(source) if blob is None else restore(blob, source, source_id, self.encoder)
        self.parent = json.loads(blob[32:]) if blob else dict(receipts=[], witness=None)
        self.frame = self.trial = self.commitment = None
        self.paid_bits: list = []
        self.serving = False
        self.seed = source.seed*100000+len(self.parent['receipts'])
        self.saved = None

    def status(self) -> dict:
        s = self.student
        prior = s.source
        k = prior.book.base.paid + prior.book.base.follow_paid + prior.book.paid + prior.paid
        return dict(lessons=len(s.ledger), registered=len(s.codes), stored=sorted(s.stored),
                    awake=sorted(s.awake), folded=s.folded, staged=self.frame is not None,
                    outstanding=self.commitment is not None, saved=self.saved,
                    paid=k+sum(d['paid'] for d in s.ledger),
                    pending_paid=sum(x['n'] for x in self.trial.trace) if self.trial else 0)

    def begin(self) -> dict:
        if self.saved or self.frame is not None or self.trial is not None:
            raise RuntimeError('One new lesson per output. Resume the last published file')
        self.trial = Trial(deepcopy(self.student), self.seed)
        return self.status()

    def observe(self, histories: list, teach: bool) -> dict:
        if self.frame is not None or type(teach) is not bool or self.commitment is not None:
            raise RuntimeError('Need a new history before asking')
        if teach and (self.trial is None or self.trial.result is not None or len(histories) != 16):
            raise ValueError('Begin a trial first and supply 16 histories')
        observe_moves(self.encoder.event, histories, (4,))
        s = self.student
        self.frame = self.encoder.encode(np.asarray(histories), s.shadow if teach else tuple(sorted(s.stored)),
                                         s.folded)
        self.serving = not teach
        return dict(rows=len(self.frame.base), retained=self.frame.state_bytes,
                    peak=self.frame.peak_bytes, rings=self.frame.dense)

    def ask(self, body: str, q: Query, render: Callable) -> dict:
        if self.frame is None:
            raise RuntimeError('Observe the histories before asking a late question')
        s = self.student
        if self.serving:
            legacy = (s.source.original(q) or
                      np.any(np.linalg.norm(s.source.c[:, 1:]-q.cue, axis=1) < 1e-6))
            pos = None if legacy else s.locate(q, body)
            if pos is None:
                scores = s.respond(self.frame, q, body)
                used = [0]
            else:
                code = s.code(pos)
                used = list(USES[abs(code)-1])
                # Only dispatch the required readout. All admitted writes were paid earlier.
                value = np.full(len(self.frame.base), int(np.sign(code)), dtype=int)
                for block, atom in TERMS[abs(code)-1]:
                    value *= self.frame.bits[:, block, atom]
                scores = q.bias+value
            reply = dict(render(scores), requested=[], read=used, standby=sorted(set(used)-s.awake))
        else:
            trial = deepcopy(self.trial)
            if (s.locate(q, body) is not None or s.source.original(q)
                    or np.any(np.linalg.norm(s.source.c[:, 1:]-q.cue, axis=1) < 1e-6)):
                raise ValueError('Use a new exercise')
            if len(trial.trace) == 8 and np.linalg.norm(trial.prompts[0].cue-q.cue) < 1e-6:
                raise ValueError('Need a distinct second wording')
            score = q.bias+residual(features(self.frame.bits), trial.proposal)
            actions, mask = trial.offer(self.frame.bits, q, body)
            if not np.array_equal(actions > 0, score >= 0):
                raise ArithmeticError('Committed and rendered actions disagree')
            reply = dict(render(score), requested=np.flatnonzero(mask).tolist(), commitment=token_hex(16))
            self.paid_bits.append(self.frame.bits[mask].tolist())
            self.commitment = reply['commitment']
            self.trial = trial
        self.frame = None
        return reply

    def feedback(self, token: str, correct: list[bool]) -> dict:
        if not isinstance(token, str) or token != self.commitment or self.trial is None:
            raise ValueError('Commitment is missing or does not match')
        trial = deepcopy(self.trial)
        row = trial.feedback(correct)
        self.trial, self.commitment = trial, None
        return dict(hits=row['hits'], paid=row['n'], window=len(trial.trace),
                    ready=trial.result is not None)

    def publish(self, dest: Path) -> dict:
        if (self.trial is None or self.trial.result is None or self.frame is not None
                or dest.suffix != '.e10' or self.saved or dest.exists() or dest.is_symlink()):
            raise ValueError('Finish the lesson and choose a fresh .e10 output')
        entries = self.parent['receipts']+[receipt(self.trial, self.seed, self.paid_bits)]
        blob = seal(self.trial.student, self.source_id, entries, self.parent['witness'])
        other = restore(blob, self.student.source, self.source_id, self.encoder)
        if not np.array_equal(other.w, self.trial.student.w) or other.ledger != self.trial.student.ledger:
            raise ArithmeticError('Replay failed')
        with NamedTemporaryFile(dir=dest.parent) as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, dest)
        self.saved = hashlib.sha256(blob).hexdigest()
        self.student, self.trial = other, None
        try:
            _sync_directory(dest)
        except OSError as exc:
            raise OSError('Output visible. Directory sync failed, verify durability before resuming') from exc
        return dict(decision=deepcopy(other.ledger[-1]), status=self.status())
