"""Offline, dataset-free E23 tests for purchase timing, graph evidence, and hidden signs."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.inlet_engine import ARMS, BUDGET, SEEDS, environment
from experiments.inlet_engine_full import future
from experiments.inlet_engine_sparse import path
from experiments.inlet_engine_score import exceptions
from mqr.studies.inlet_engine import Archive, CODES, SIGNS, Student, mixture

VOTES = np.array([.05, .8, .3, .2, .6, .9, .1, .97, .11])


def teach(s: Student, user: int, phrase: int, sign: int, n: int = 2) -> None:
    s.begin(user, phrase, np.zeros(2), True)
    for _ in range(n):
        _, buy, _, answer = s.offer(VOTES, 0)
        # The diagnostic probe's high probability favors choosing the second stone.
        s.settle(bool(answer == sign) if buy else None)
    s.finish()


class TestInletEngine(unittest.TestCase):
    def test_public_coverage_and_hidden_reversals(self) -> None:
        for seed in SEEDS:
            data = environment(seed)
            ids = [(c.speaker, c.phrase) for c in data]
            self.assertEqual(len(set(ids[:17])), 17)
            self.assertEqual(ids[17:], [ids[0], ids[7]])
            self.assertEqual({c.phrase for c in data[:7]}, set(range(4)))
            self.assertEqual({c.speaker for c in data[:7]}, set(range(4)))
            self.assertEqual(int(exceptions(data).sum()), 1)
            new, flip = future(seed)
            self.assertTrue(all((c.speaker, c.phrase) not in ids for c in new[:3]))
            self.assertIn(new[-1], data[7:15])
            person = {x.speaker:x.orientations[0] ^ x.reverse for x in data[:7]}
            self.assertEqual([x.orientations[0] ^ x.reverse ^ person[x.speaker] for x in new[:3]],
                             [int(j == flip) for j in range(3)])

    def test_orthogonal_immutable_archive(self) -> None:
        np.testing.assert_allclose(CODES @ CODES.T, np.eye(32), atol=1.e-14)
        bank = Archive()
        values = np.random.default_rng(23199).random(24)
        for k, p in enumerate(values):
            bank.register(k, float(p))
            np.testing.assert_allclose([bank.read(i) for i in range(k+1)],
                                       values[:k+1], atol=1.e-14, rtol=0.)
        with self.assertRaises(ValueError):
            bank.register(1, .7)

    def test_persistence_not_unseen_identifier_shortcut(self) -> None:
        graph, table = Student('graph'), Student('table')
        for student in (graph, table):
            for k in ((0, 0, 1), (0, 1, 0), (1, 0, 1)):
                teach(student, *k)
        self.assertLess(graph.begin(1, 1, np.zeros(2), False), .14)
        self.assertAlmostEqual(table.begin(1, 1, np.zeros(2), False), .5)

    def test_reliability_is_course_local_and_exact(self) -> None:
        s = Student('graph')
        teach(s, 2, 1, 1)
        teach(s, 3, 1, 0)
        theta = np.array([.4, -.2])
        s.begin(2, 3, theta, False)
        prior = s.q.copy()
        odds = np.where((SIGNS[:, 2] == SIGNS[:, 7])[:, None],
                        np.array([.875, .125]), np.array([.125, .875]))
        evidence = prior[:, None] * odds
        for v, expected in [(.7, 0), (.85, 1), (.72, 0)]:
            _, buy, _, response = s.offer(np.full(9, v), 0)
            self.assertTrue(buy)
            s.settle(bool(response == expected))
            evidence *= np.array([v, 1.-v]) if expected else np.array([1.-v, v])
            evidence /= evidence.sum()
            self.assertAlmostEqual(s.p, evidence[:, 0].sum(), places=13)
        s.finish()
        np.testing.assert_allclose(evidence.sum(1), s.q, atol=1.e-14, rtol=0.)

    def test_no_unpaid_or_uncommitted_feedback(self) -> None:
        s = Student('matched')
        s.begin(2, 3, np.zeros(2), False)
        with self.assertRaises(ValueError):
            s.settle(None)
        _, buy, _, _ = s.offer(VOTES, 0, False)
        self.assertFalse(buy)
        with self.assertRaises(ValueError):
            s.settle(True)
        with self.assertRaises(ValueError):
            s.offer(VOTES, 1, False)
        s.settle(None)
        self.assertEqual(s.p, .5)
        self.assertEqual(s.paid, 0)

    def test_query_menu_does_not_change_physical_choice(self) -> None:
        actions, probes = [], []
        for source in (VOTES, np.r_[VOTES[0], VOTES[:0:-1]]):
            s = Student('table')
            s.begin(0, 2, np.zeros(2), False)
            a, _, k, _ = s.offer(source, 0)
            self.assertNotEqual(k, 0)
            actions.append(a)
            probes.append(k)
        self.assertEqual(actions[0], actions[1])
        self.assertNotEqual(probes[0], probes[1])

    def test_revisit_is_unbilled_and_frozen(self) -> None:
        for mode in ARMS['structured']:
            if mode == 'matched':
                continue
            s = Student(mode)
            teach(s, 1, 1, 1)
            q, bank = s.q.copy(), s.archive.bank.copy()
            s.begin(1, 1, np.array([2., -3.]), False)
            for _ in range(BUDGET):
                self.assertFalse(s.offer(VOTES, 0)[1])
                s.settle(None)
            s.finish()
            np.testing.assert_array_equal(q, s.q)
            np.testing.assert_array_equal(bank, s.archive.bank)

    def test_uncertainty_along_tree_path(self) -> None:
        edges = [(0, 4, -.6), (1, 4, .7), (1, 6, .3), (2, 4, -.1)]
        self.assertEqual(path(edges, 0, 6, True), -1.)
        self.assertAlmostEqual(path(edges, 0, 6, False), -.126)
        self.assertAlmostEqual(path(edges, 6, 0, False), -.126)
        with self.assertRaises(ValueError):
            path(edges, 0, 7, False)

    def test_blind_exam_reduction(self) -> None:
        rng = np.random.default_rng(23100)
        z = rng.uniform(0., 1., 30)
        z[0] = .5
        y = rng.integers(2, size=30)
        for p in (0., .1, .5, .93, 1.):
            for flip in (0, 1):
                target = np.stack([y ^ slot ^ flip for slot in range(2)])
                pred = np.stack([mixture(p, z, slot) for slot in range(2)])
                sign = (1-2*flip)*(2.*p-1.)
                centered = y-.5
                g = np.mean(np.sign(z-.5)*centered)
                self.assertAlmostEqual(float(((pred > .5) == target).mean()),
                                       .5+np.sign(sign)*g)
                self.assertAlmostEqual(float(((pred-target)**2).mean()),
                                       float(((sign*(z-.5)-centered)**2).mean()))


if __name__ == '__main__':
    unittest.main()
