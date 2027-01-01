"""A resumable online student. One session owns the model and delayed paid feedback."""
from __future__ import annotations

import io
import json

import numpy as np

from mqr.studies.relay_student import Learner, Query


class Session:
    """Checkpoint at a completed teaching window. No language weights in the archive."""

    def __init__(self, student: Learner, feature_version: str, use_prior: bool = True):
        self.student = student
        self.feature_version = feature_version
        self.use_prior = use_prior
        self.saved: list[np.ndarray] = []
        self.queued: dict[bytes, tuple[Query, list, list]] = {}
        self.paid = 0

    @staticmethod
    def _validate_pending(width: int, query: Query, states: np.ndarray,
                          labels: np.ndarray) -> None:
        if (not 0 < len(states) <= 15 or states.shape != (len(states), 2, width)
                or labels.shape != (len(states),) or not np.isin(labels, (-1, 1)).all()
                or not np.isfinite(states).all() or query.cue.ndim != 1
                or not query.cue.size or not np.isfinite(query.cue).all()
                or not np.isfinite([query.bias, query.scale]).all() or query.scale <= 0):
            raise ValueError('Invalid pending feedback')

    def observe(self, states: dict[int, np.ndarray], query: Query, signed: np.ndarray) -> None:
        """Process a 16-row principal feedback window."""
        self.student.learn(states, query, signed)
        self.paid += len(signed)

    def delay(self, state: np.ndarray, query: Query, signed: int) -> None:
        """Append one paid answer. Update only when the same cue has a full window."""
        s = self.student
        self._validate_pending(s.width, query, state[None], np.array([signed]))
        if s.search.probes or state.shape != (2, s.width) or signed not in (-1, 1):
            raise ValueError('Delayed observations require a locked gate and a signed target')
        if s.keys and query.cue.shape != s.keys[0].shape:
            raise ValueError('Unexpected query dimension')
        key = query.cue.astype(float).tobytes()
        q, states, ys = self.queued.setdefault(key, (query, [], []))
        if q.bias != query.bias or q.scale != query.scale:
            raise ValueError('A cue changed without a feature version change')
        states.append(state.copy())
        ys.append(int(signed))
        self.paid += 1
        if len(ys) == 16:
            s.learn({s.search.selected: np.stack(states)}, q, np.asarray(ys))
            del self.queued[key]

    def archive(self, states: dict[int, np.ndarray], query: Query, y: np.ndarray,
                pre_linear: np.ndarray) -> None:
        """Archive a pre-update direction only when it predicted at least 13/16."""
        from mqr.studies.relay_student import design
        s = self.student
        if len(self.saved) < 4:
            x = design(states[s.search.selected])[:, 1:1+2*s.width]
            if np.sum(np.where(x @ pre_linear >= 0, 1, -1) == y) >= 13:
                self.saved.append(pre_linear.copy())
        s.directions = list(self.saved) if self.use_prior else []
        s.retain(*self._protection_window(states, query, y), store_direction=False)

    def _protection_window(self, states: dict[int, np.ndarray], query: Query, y: np.ndarray) -> tuple:
        """Override the archive evidence without changing direction discovery."""
        return states, query, y

    def pending(self) -> int:
        return sum(len(ys) for _, _, ys in self.queued.values())

    def _route_state(self) -> dict:
        return {}

    @staticmethod
    def _student(route: dict, **kwargs) -> Learner:
        if route:
            raise ValueError('Use the original session type to restore this router')
        return Learner(**kwargs)

    def dump(self) -> bytes:
        """Numeric arrays and JSON only. Caller provides durable atomic storage."""
        s = self.student
        if self.paid != self.pending()+s.n:
            raise RuntimeError('Feedback ledger mismatch')
        g = s.search
        meta = dict(version=1, feature=self.feature_version, prior=self.use_prior, paid=self.paid,
                    route=self._route_state(),
                    width=s.width, slots=len(s.context), shared=float(s.context[0, 0]),
                    guard=s.guard, knowledge=s.knowledge, n=s.n, random=s.rng.bit_generator.state,
                    gates=g.gates, selected=g.selected, risk=g.risk, seen=g.seen,
                    bindings=s.bindings, log=s.log, anchors=[slot for _, slot, _ in s.anchors],
                    pending=[(q.bias, q.scale) for q, _, _ in self.queued.values()])
        fields = dict(meta=json.dumps(meta, allow_nan=False), w=s.w,
                      keys=np.asarray(s.keys), directions=np.asarray(self.saved))
        for k, p in g.probes.items():
            fields[f'probe{k}'] = p
        for i, (x, _, floor) in enumerate(s.anchors):
            fields[f'x{i}'] = x
            fields[f'floor{i}'] = floor
        for i, (q, states, ys) in enumerate(self.queued.values()):
            fields[f'cue{i}'] = q.cue
            fields[f'states{i}'] = np.stack(states)
            fields[f'y{i}'] = np.asarray(ys)
        stream = io.BytesIO()
        np.savez(stream, **fields)
        return stream.getvalue()

    @classmethod
    def load(cls, payload: bytes, feature_version: str) -> Session:
        """Fail closed if the cached encoder or any retained floor no longer matches."""
        with np.load(io.BytesIO(payload), allow_pickle=False) as fields:
            meta = json.loads(str(fields['meta']))
            if meta['version'] != 1 or meta['feature'] != feature_version:
                raise ValueError('Incompatible model or encoding')
            s = cls._student(meta.get('route', {}), width=meta['width'], guard=meta['guard'],
                             knowledge=meta['knowledge'], slots=meta['slots'],
                             shared=meta['shared'], gates=tuple(meta['gates']))
            session = cls(s, feature_version, meta['prior'])
            if fields['w'].shape != s.w.shape or not np.isfinite(fields['w']).all():
                raise ValueError('Invalid readout')
            s.w = fields['w']
            s.keys = list(fields['keys'])
            s.bindings = meta['bindings']
            s.log, s.n, session.paid = meta['log'], meta['n'], meta['paid']
            s.rng.bit_generator.state = meta['random']
            g = s.search
            g.selected, g.seen = meta['selected'], meta['seen']
            g.risk = {int(k): v for k, v in meta['risk'].items()}
            g.probes = {k: fields[f'probe{k}'] for k in g.gates} if g.seen < 64 else {}
            session.saved = list(fields['directions'])
            s.directions = list(session.saved) if session.use_prior else []
            s.anchors = [(fields[f'x{i}'], slot, fields[f'floor{i}'])
                         for i, slot in enumerate(meta['anchors'])]
            for i, (b, scale) in enumerate(meta['pending']):
                q = Query(fields[f'cue{i}'], b, scale)
                states, ys = fields[f'states{i}'], fields[f'y{i}']
                cls._validate_pending(s.width, q, states, ys)
                key = q.cue.astype(float).tobytes()
                if (g.probes or key in session.queued
                        or (s.keys and q.cue.shape != s.keys[0].shape)):
                    raise ValueError('Invalid queue key or unlocked gate')
                session.queued[key] = (q, list(states), ys.tolist())
        if s.n + session.pending() != session.paid or len(s.keys) != len(s.bindings):
            raise ValueError('Incomplete session')
        if (s.n != 16*len(s.log) or g.selected not in g.gates or g.seen != min(64, s.n)
                or any(not 0 <= i < len(s.context) for i in s.bindings)
                or any(not np.isfinite(x).all() for x in s.keys+session.saved)
                or any(x.shape != (2*s.width,) for x in session.saved)
                or any(v.shape != (len(s.w),) or not np.isfinite(v).all()
                       for v in g.probes.values())):
            raise ValueError('Inconsistent model state')
        if s.anchors:
            slack = s._constraints()[1]
            if not np.isfinite(slack).all() or np.min(slack) < -1e-8:
                raise ValueError('Old behavior no longer feasible')
        return session
