"""Offline invariants for cue distances, recent-slot routing and resumable context."""
from __future__ import annotations

import io
import json
import unittest

import numpy as np

from mqr.studies.bridge_student import unit
from mqr.studies.relay_route import ContextSession, RouteLearner
from mqr.studies.relay_session import Session
from mqr.studies.relay_student import Learner, Query, design


def cue(values: list[float] | np.ndarray, bias: float = 0.) -> Query:
    return Query(unit(np.asarray(values, dtype=float)), bias, 1.)


def context_payload(payload: bytes, **changes) -> bytes:
    """Change the context metadata without corrupting the numerical arrays."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        fields = dict(data)
    meta = json.loads(str(fields['meta']))
    meta['route'].update(changes)
    fields['meta'] = json.dumps(meta)
    stream = io.BytesIO()
    np.savez(stream, **fields)
    return stream.getvalue()


class RouteTests(unittest.TestCase):
    def test_empty_route_and_empty_context_restore(self) -> None:
        for align in (False, True):
            for continuity in (False, True):
                s = ContextSession(RouteLearner(2, align=align, continuity=continuity), 'v1')
                after = ContextSession.load(s.dump(), 'v1')
                for student in (s.student, after.student):
                    q = cue([1., 0.], -.42)
                    self.assertEqual(student.route(q), (-1, -1.))
                    self.assertEqual(student.recent, -1)
                    self.assertEqual((student.align, student.continuity), (align, continuity))
                    x = design(np.zeros((3, 2, 2)))
                    np.testing.assert_array_equal(student.score(x, q), [-.42]*3)
                    self.assertEqual(student.keys, [])

    def test_exact_match_beats_recent_but_small_gap_can_be_overridden(self) -> None:
        first = cue([1., 0.])
        recent = cue([.9, np.sqrt(.19)])
        almost = cue([1., .01])
        far = cue([.8, -.6])
        for align in (False, True):
            learner = RouteLearner(2, align=align, continuity=True)
            learner.keys = [first.cue, recent.cue]
            learner.bindings = [0, 1]
            learner.recent = 1
            # The recent slot lies inside the .36 squared-distance allowance.
            self.assertLess(learner.distances(first.cue)[1], .36)
            self.assertEqual(learner.route(first), (0, 1.))
            self.assertEqual(learner.route(cue([1., 1e-6]))[0], 0)
            slot, sim = learner.route(almost)
            self.assertEqual(slot, 1)
            # Similarity is the original nearest cosine, not that of the override.
            self.assertAlmostEqual(sim, first.cue @ almost.cue)
            self.assertGreater(sim, recent.cue @ almost.cue)
            distances = learner.distances(far.cue)
            self.assertGreater(distances[1]-distances[0], .36)
            self.assertEqual(learner.route(far)[0], 0)
            learner.recent = -1
            self.assertEqual(learner.route(almost)[0], 0)
            learner.recent = 1
            learner.continuity = False
            self.assertEqual(learner.route(almost)[0], 0)

    def test_aligned_ridge_distances_match_explicit_projection(self) -> None:
        # Rank deficiency is intentional. Centering and repeated rows are realistic.
        rng = np.random.default_rng(38751)
        keys = unit(rng.normal(size=(9, 6)))
        keys[3] = keys[2]
        slot = np.array([3, 3, 0, 0, 0, 4, 4, 4, 2])
        learner = RouteLearner(3, align=True, continuity=False)
        learner.keys = list(keys)
        learner.bindings = slot.tolist()
        differences = []
        for k in np.unique(slot):
            members = keys[slot == k]
            differences.extend(members - members.mean(0))
        d = np.stack(differences)
        # Primal metric M=(I+D^T D/lambda)^-1, computed independently
        # of the learner's smaller dual system. This is a ridge shrinkage.
        metric = np.linalg.solve(np.eye(6) + d.T @ d / .01, np.eye(6))
        eigen = np.linalg.eigvalsh(metric)
        self.assertGreater(eigen.min(), 0.)
        self.assertLessEqual(eigen.max(), 1. + 1e-12)
        for query in unit(rng.normal(size=(12, 6))):
            residual = keys-query
            raw = (residual**2).sum(1)
            explicit = np.einsum('nd,de,ne->n', residual, metric, residual)
            actual = learner.distances(query)
            np.testing.assert_allclose(actual, explicit, atol=1e-12, rtol=1e-12)
            self.assertTrue((actual >= 0).all())
            self.assertTrue((actual <= raw + 1e-12).all())
            # The equivalent sum of squared residuals includes the ridge penalty.
            z = np.linalg.lstsq(np.vstack((d.T, .1*np.eye(len(d)))),
                                np.vstack((residual.T, np.zeros((len(d), len(keys))))),
                                rcond=None)[0]
            penalized = np.sum((residual.T - d.T @ z)**2, axis=0) + .01*np.sum(z**2, axis=0)
            np.testing.assert_allclose(actual, penalized, atol=1e-12, rtol=1e-12)

    def test_alignment_can_change_ranking_only_after_within_slot_evidence(self) -> None:
        a = np.sqrt(1. - .56**2)
        keys = np.array([[a, .56], [-a, .56], [0., 1.]])
        student = RouteLearner(2, align=True, continuity=False)
        student.keys = list(keys)
        student.bindings = [0, 2, 1]
        q = cue([.6, .8])
        raw = np.sum((keys-q.cue)**2, axis=1)
        np.testing.assert_allclose(student.distances(q.cue), raw, atol=1e-13)
        self.assertEqual(student.route(q)[0], 0)
        student.bindings = [0, 0, 1]
        self.assertEqual(student.route(q)[0], 1)
        self.assertEqual(student.route(cue(keys[0]))[0], 0)
        student.align = False
        self.assertEqual(student.route(q)[0], 0)

    def test_context_replay_restores_recent_and_queued_followups(self) -> None:
        model = RouteLearner(2, align=True, continuity=True, gates=(4,), slots=5, shared=.25)
        s = ContextSession(model, 'fixed', use_prior=False)
        a, b = cue([1., 0.]), cue([.9, np.sqrt(.19)])
        near_b = cue([.91, np.sqrt(1. - .91**2)])
        signs = np.tile(np.array([1, -1]), 8)
        data = np.zeros((16, 2, 2))
        data[:, 0, 0] = signs
        for _ in range(4):
            s.observe({4: data}, a, signs)
        self.assertEqual(model.recent, 0)
        for i in range(7):
            s.delay(data[i], b, int(-signs[i]))
        copied = ContextSession.load(s.dump(), 'fixed')
        self.assertIsInstance(copied.student, RouteLearner)
        self.assertTrue(copied.student.align and copied.student.continuity)
        self.assertFalse(copied.use_prior)
        self.assertEqual((copied.paid, copied.pending()), (71, 7))
        for current in (s, copied):
            for i in range(7, 16):
                current.delay(data[i], b, int(-signs[i]))
            # A paid follow-up can bind a new slot, but cannot replace primary recency.
            self.assertEqual(current.pending(), 0)
            self.assertEqual(current.student.bindings, [0, 1])
            self.assertEqual(current.student.recent, 0)
            self.assertEqual(current.student.route(b)[0], 1)
            self.assertEqual(current.student.route(near_b)[0], 0)
            current.observe({4: data}, b, -signs)
            self.assertEqual(current.student.recent, 1)
            self.assertEqual(current.student.route(near_b)[0], 1)
            self.assertEqual(current.student.route(a)[0], 0)
        restored = ContextSession.load(copied.dump(), 'fixed')
        self.assertEqual(restored.student.recent, 1)
        self.assertEqual(restored.paid, 96)
        self.assertEqual(restored.student.log, s.student.log)
        np.testing.assert_array_equal(restored.student.w, s.student.w)
        for q in [a, b, near_b]:
            np.testing.assert_array_equal(restored.student.score(design(data), q),
                                          s.student.score(design(data), q))

    def test_cross_type_and_invalid_recent_rejected(self) -> None:
        s = ContextSession(RouteLearner(2, align=True, continuity=False, slots=3), 'fixed')
        blob = s.dump()
        with self.assertRaises(ValueError):
            Session.load(blob, 'fixed')
        with self.assertRaises(ValueError):
            ContextSession.load(Session(Learner(2), 'fixed').dump(), 'fixed')
        with self.assertRaises(ValueError):
            ContextSession.load(blob, 'other')
        self.assertEqual(s.student.distances(np.ones(2)).size, 0)
        for flag in ('align', 'continuity'):
            with self.assertRaises(ValueError):
                ContextSession.load(context_payload(blob, **{flag: 'False'}), 'fixed')
        for recent in (-2, 3, .5, 0, False):
            with self.assertRaises(ValueError):
                ContextSession.load(context_payload(blob, recent=recent), 'fixed')


if __name__ == '__main__':
    unittest.main()
