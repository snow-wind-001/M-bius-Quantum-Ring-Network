"""Transactional E13 council coaching and publication for externally supplied feedback."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from typing import Callable

import numpy as np

from mqr.studies import harbor_checkpoint
from mqr.studies.compose_student import sign
from mqr.studies.harbor_turn import Adaptive
from mqr.studies.harbor_cover import Coverage
from mqr.studies.relay_student import Query
from mqr.studies.stride_fold import GuardedEncoder
from mqr.studies.tide_coach import Coach as Base
from mqr.studies.tide_student import Learner


class Coach(Base):
    """Rebuild historical choices and accept only post-action verdicts for selected rows."""

    def __init__(self, parent: Learner, root: str, event: np.ndarray, blob: bytes | None = None,
                 route: str = 'quarter', *, cover: bool = False):
        self.root = root
        self.encoder = GuardedEncoder(parent.parent.parent,event)
        if blob is None:
            self.student, self.records = Adaptive(parent,'early',route), []
        else:
            self.student, self.records = harbor_checkpoint.load(blob,parent,root)
            if self.student.context.mode != 'early' or self.student.route != route:
                raise ValueError('Mismatched E13 method')
        if cover and not isinstance(self.student,Coverage):
            self.student = Coverage.extend(self.student)
        self.initial = len(self.records)
        self.window = self.saved = self.pending = None
        old = parent.parent.parent
        b = old.source.book
        self.prior = (b.base.paid+b.base.follow_paid+b.paid+old.source.paid
                      +sum(r['paid'] for r in old.ledger)+parent.parent.paid+parent.paid)

    def status(self) -> dict:
        s = self.student
        return dict(paid=s.paid, cumulative=self.prior+s.paid, route=s.route, chart=s.chart,
                    coverage=s.policy if isinstance(s,Coverage) else None,
                    lessons=len(s.ledger), learned=len(s.index), keys=len(s.c),
                    window=0 if s.trial is None else s.trial.window,
                    staged=self.window is not None, outstanding=self.pending is not None,
                    compact=self.encoder.folded, drift=s.check(), saved=self.saved,
                    unsaved=len(self.records)-self.initial)

    def ask(self, body: str, q: Query, render: Callable) -> dict:
        if self.window is None:
            raise RuntimeError('Observe histories before asking')
        frame, teach = self.window
        s = self.student
        if teach:
            stage = deepcopy(s,{id(s.parent):s.parent})
            lottery = np.sort(np.random.default_rng([s.parent.parent.parent.source.seed,15171,len(self.records)])
                              .choice(32,2,replace=False))
            query = stage.query(q)
            scores, ids = stage.offer(frame.bits,body,query,lottery)
            result = render(scores)
            token = token_hex(16)
            receipt = body,query,frame.bits,lottery,sign(scores),ids
            self.pending = token,stage,receipt
            result = dict(result, requested=ids.tolist(),commitment=token)
        else:
            result = dict(render(s.answer(frame,body,q)),requested=[])
        self.window = None
        return result

    def publish(self, dest: Path) -> dict:
        if (self.pending is not None or self.window is not None or self.saved
                or len(self.records)==self.initial):
            raise RuntimeError('No new settled work to publish')
        blob = harbor_checkpoint.dump(self.student,self.root,self.records)
        harbor_checkpoint.write(dest,blob)
        self.saved = sha256(blob).hexdigest()
        self.initial = len(self.records)
        return self.status()
