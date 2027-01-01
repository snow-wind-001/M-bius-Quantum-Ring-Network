"""Experience-dependent question distances, separate from the behavior metric."""
from __future__ import annotations

import numpy as np

from mqr.studies.relay_session import Session
from mqr.studies.relay_student import Learner, Query


class RouteLearner(Learner):
    def __init__(self, width: int, *, align: bool, continuity: bool, **kwargs):
        super().__init__(width, **kwargs)
        self.align = align
        self.continuity = continuity
        self.recent = -1

    def distances(self, cue: np.ndarray) -> np.ndarray:
        """Ridge residual after explaining cue differences by past within-slot changes."""
        if not self.keys:
            return np.empty(0)
        keys = np.stack(self.keys)
        residual = keys-cue
        dist = np.sum(residual**2, axis=1)
        if self.align:
            differences = []
            for i in sorted(set(self.bindings)):
                members = keys[np.asarray(self.bindings) == i]
                if len(members) > 1:
                    differences.extend(members-members.mean(0))
            if differences:
                d = np.stack(differences)
                proj = d @ residual.T
                gram = d @ d.T + .01*np.eye(len(d))
                dist -= np.sum(proj*np.linalg.solve(gram, proj), axis=0)
        return np.maximum(0., dist)

    def route(self, query: Query) -> tuple[int, float]:
        """Keep the original cosine for exact identity checks in the teaching API."""
        slot, sim = super().route(query)
        if slot < 0 or sim > 1.-1e-9 or (not self.align and not self.continuity):
            return slot, sim
        dist = self.distances(query.cue)
        idx = int(np.argmin(dist))
        if self.continuity and self.recent >= 0:
            recent = np.asarray(self.bindings) == self.recent
            if recent.any() and dist[recent].min() <= dist[idx]+.36:
                return self.recent, sim
        return self.bindings[idx], sim


class ContextSession(Session):
    """Keep one primary prompt context across lessons without boundary hints."""

    def observe(self, states: dict[int, np.ndarray], query: Query, signed: np.ndarray) -> None:
        super().observe(states, query, signed)
        self.student.recent = self.student.log[-1]['slot']

    @classmethod
    def load(cls, payload: bytes, feature_version: str) -> ContextSession:
        """Restore the recent principal slot only if it has an observed key."""
        session = super().load(payload, feature_version)
        s = session.student
        if s.recent != -1 and s.recent not in s.bindings:
            raise ValueError('Unbound recent slot')
        return session

    def _route_state(self) -> dict:
        s = self.student
        return dict(align=s.align, continuity=s.continuity, recent=s.recent)

    @staticmethod
    def _student(route: dict, **kwargs) -> RouteLearner:
        if (set(route) != {'align', 'continuity', 'recent'}
                or type(route['recent']) is not int or type(route['align']) is not bool
                or type(route['continuity']) is not bool):
            raise ValueError('Missing context state')
        s = RouteLearner(align=route['align'], continuity=route['continuity'], **kwargs)
        if not -1 <= route['recent'] < len(s.context):
            raise ValueError('Recent slot outside dictionary')
        s.recent = route['recent']
        return s
