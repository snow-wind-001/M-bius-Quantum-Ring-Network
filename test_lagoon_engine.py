"""E24 deterministic offline tests. No data, subprocess or network needed."""
import unittest

import numpy as np

from experiments.lagoon_engine import SEEDS, courses, environment
from experiments.lagoon_engine_score import METRICS, group_report, masks
from mqr.studies.lagoon_engine import ADDRESS, MODES, RELATION, Learner, Register

PARAMS = (.25, .94, .3)


def buy(s: Learner, value: float, label: int) -> None:
    _, paid, _, response = s.offer(np.full(9, value), 0)
    if not paid:
        raise ValueError('Expected purchase')
    s.settle(bool(response == label))


class TestLagoon(unittest.TestCase):
    def test_schedule_uniqueness_hidden_modes_and_return(self) -> None:
        streams = []
        for seed in SEEDS:
            change, pair, data = courses(seed)
            streams.append(dict(commands=data, change=change, swap=pair))
            self.assertTrue(9 <= change <= 15)
            self.assertEqual(24, len({(x['room'], x['edge']) for x in data}))
            self.assertEqual(data[24:], [data[0], data[2]])
            teacher = {4*c.speaker+c.phrase for c in environment(seed)[:7]}
            self.assertEqual(len(teacher), 7)
            self.assertFalse(teacher.intersection(c['edge'] for c in data))
            early = {c['room']:c['mode'] for c in data[:change]}
            for i, c in enumerate(data[:24]):
                other = sum(pair)-c['room'] if i >= change and c['room'] in pair else c['room']
                self.assertEqual(c['mode'], early[other])
            for room in range(3):
                self.assertEqual(sum(x['room'] == room for x in data[:24]), 8)
        m = masks(streams)
        for name, count in dict(novel=24, revisit=2, early=6, late=6, first_after=2,
                                second_after=2, same_names=2).items():
            np.testing.assert_array_equal(m[name].sum(1), count)

    def test_exact_transition_and_shared_orientation(self) -> None:
        rng = np.random.default_rng(24077)
        for room in range(3):
            s = Learner('switch', PARAMS)
            s.q = rng.dirichlet(np.ones(s.q.size)).reshape(s.q.shape)
            stay = np.delete(MODES, room, 1)
            common = np.all(stay[:, None, :] == stay[None, :, :], axis=-1)
            transition = .75*np.eye(27)+.25*common/3.
            q = s.q@transition
            r = .5+.5*RELATION[:, 3, None]*.94*MODES[:, room]
            joint = q[:, :, None]*np.stack([r, 1-r], axis=2)
            prior = s.begin_task(3, room)
            self.assertAlmostEqual(prior, joint[:, :, 0].sum(), places=14)
            for z, label in [(.8, 1), (.83, 0)]:
                buy(s, z, label)
                joint *= [z, 1.-z] if label else [1.-z, z]
                joint /= joint.sum()
                self.assertAlmostEqual(s.p, joint[:, :, 0].sum(), places=14)
                np.testing.assert_allclose(s.q, q, atol=1.e-16, rtol=0)
            s.finish()
            np.testing.assert_allclose(s.q, joint.sum(2), atol=1.e-16, rtol=0)

    def test_tree_factorization_exact(self) -> None:
        tree = Learner('tree', PARAMS)
        for edge, label in [(0, 1), (1, 0), (4, 1)]:
            tree.begin_task(edge, 3)
            buy(tree, .89, label)
            tree.finish()
        self.assertAlmostEqual(tree.begin_task(5, 2), .5-.5*.75*.78**3)

    def test_update_of_unreliable_source_does_not_spill(self) -> None:
        for arm in ('switch', 'recent'):
            s = Learner(arm, PARAMS)
            s.q[1:, :] = 0.
            s.q /= s.q.sum()
            self.assertAlmostEqual(s.begin_task(0, 0), .5)
            buy(s, .95, 0)
            s.finish()
            self.assertEqual(s.begin_task(1, 1), .5)
            buy(s, .95, 1)
            s.finish()
            self.assertLess(s.begin_task(2, 0), .4)

    def test_late_learner_starts_free_then_accumulates(self) -> None:
        for mode in ('late', 'local'):
            s = Learner(mode, PARAMS)
            with self.assertRaises(ValueError):
                s.begin_task(1, 3)
            for k in (0, 1, 4):
                self.assertEqual(s.begin_task(k, 0), .5)
                buy(s, .95, 1)
                s.finish()
            self.assertEqual(s.begin_task(5, 0) > .5, mode == 'late')

    def test_orthogonal_bank_noninterference(self) -> None:
        np.testing.assert_allclose(ADDRESS@ADDRESS.T, np.eye(64), atol=1.e-14, rtol=0.)
        reg = Register()
        rng = np.random.default_rng(24567)
        points = rng.random(64)
        for j in rng.permutation(64):
            reg.register(j, points[j])
        np.testing.assert_allclose([reg.read(i) for i in range(64)], points,
                                   atol=1.e-14, rtol=0.)
        with self.assertRaises(ValueError):
            reg.register(0, .5)
        with self.assertRaises(ValueError):
            reg.read(-1)

    def test_payments_stop_and_revisit(self) -> None:
        s = Learner('switch', PARAMS)
        s.begin_task(0, 0)
        with self.assertRaises(ValueError):
            s.settle(True)
        first, paid, _, response = s.offer(np.full(9, .98), 0)
        self.assertEqual(first, 0)
        self.assertTrue(paid)
        with self.assertRaises(ValueError):
            s.settle(None)
        s.settle(bool(response == 1))
        self.assertFalse(s.offer(np.full(9, .98), 0)[1])
        with self.assertRaises(ValueError):
            s.settle(True)
        s.settle(None)
        s.finish()
        q = s.q.copy()
        self.assertAlmostEqual(s.begin_task(0, 0), .98)
        self.assertFalse(s.offer(np.full(9, .98), 0)[1])
        s.settle(None)
        self.assertEqual(s.finish(), 0.)
        np.testing.assert_array_equal(s.q, q)

    def test_bootstrap_equal_people_and_failures_retained(self) -> None:
        raw = np.zeros((2, 3, len(METRICS)))
        raw[0, 0, 0] = 1.
        raw[:, :, 4:7] = 1.
        out = group_report(dict(switch=raw), np.array([[1, 0, 0], [1, 1, 1]], bool),
                           np.array([.25, .25]), np.eye(2), np.eye(2))['arms']['switch']
        self.assertEqual(out['values']['first'][0], .5)
        self.assertEqual(out['values']['exam2'][0], .75)
        self.assertEqual(out['attained'], 0)
        self.assertEqual(out['capped_n80'], 3.)


if __name__ == '__main__':
    unittest.main()
