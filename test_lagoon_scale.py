"""Offline E24 invariants. No board or replay access in the student."""
from itertools import product
import random
import unittest

import numpy as np

from experiments.lagoon_scale import Task, course, intervention, opening, schedule
from mqr.studies.lagoon_scale import (Bank, COUNT, LOG_PRIOR, PROGRAMS, REQUIRES,
                                     Race, Student, action, answers, mix, rotate, unmix)
from mqr.studies.lagoon_scale_pack import PhaseBank, spin
from mqr.studies.lagoon_scale_prior import Candidate, Competition


def episode(student, name='test'):
    student.start()
    for p in range(70):
        student.observe(p, p % 8 if p < 16 else 8)
    return student.act(name, (85, 98))


class ReversibleCoding(unittest.TestCase):
    def test_full_symbol_and_rotation_lattice(self):
        for a, b in product(range(101), repeat=2):
            x, y = (2*a-101 if a else 0), (2*b-101 if b else 0)
            for phase in range(4):
                p, q = spin(a, b, phase)
                i, j = (2*p-101 if p else 0), (2*q-101 if q else 0)
                self.assertEqual(rotate(x+y, x-y, phase), (i+j, i-j))
                self.assertEqual(spin(p, q, -phase), (a, b))
            if a and b:
                u, v = mix(a-1, b-1)
                self.assertEqual((2*u, 2*v), (x+y, x-y))
                self.assertEqual(unmix(u, v), (a-1, b-1))
                self.assertEqual(2*(u*u+v*v), x*x+y*y)

    def test_orthogonality_and_nonorthogonal_inverse(self):
        for i in range(4):
            q = np.asarray([rotate(1, 0, i), rotate(0, 1, i)]).T
            np.testing.assert_array_equal(q.T@q, np.eye(2))
        t = np.array([[1, 0], [-1, 1]])
        self.assertFalse(np.array_equal(t.T@t, np.eye(2)))
        np.testing.assert_array_equal(np.array([[1, 0], [1, 1]])@t, np.eye(2))

    def test_actual_hard_byte_limits(self):
        for mode, size in dict(ring4=10, ring3=8, shear4=9, slots4=9, fade4=10, fifo7=10,
                               fifo32=44, packed5=10, packed8=15).items():
            bank = Bank(mode)
            bank.begin((1 << min(8, bank.capacity))-1)
            self.assertEqual(len(bank.data), size)
            if bank.capacity < 8:
                with self.assertRaises(ValueError):
                    bank.begin(255)
        p = PhaseBank()
        p.begin(31)
        self.assertEqual(len(p.data), 10)
        with self.assertRaises(ValueError):
            p.begin(63)
        with self.assertRaises(AttributeError):
            p.history = []

    def test_stream_tags_arbitrary_order_and_length(self):
        rng = random.Random(24622)
        for length in (33, 64, 73, 84, 128, 257):
            tags = list(range(8))*2 + [8]*(length-16)
            rng.shuffle(tags)
            values = [rng.randrange(100) for _ in tags]
            for mask in (0, 65, 23, 195, 227):
                expected = {j: tuple(p for p, t in zip(values, tags) if t == j)
                            for j in range(8) if mask & (1 << j)}
                banks = [PhaseBank(), Bank('packed5')]
                if mask.bit_count() <= 4:
                    banks += [Bank(m) for m in ('ring4', 'slots4', 'shear4')]
                for bank in banks:
                    bank.begin(mask)
                    for p, tag in zip(values, tags):
                        bank.push(p, tag)
                    self.assertEqual(bank.read(), expected)

    def test_quantized_decay_is_actually_lossy(self):
        h = Bank('fade4')
        h.begin(1)
        h.push(0, 0)
        h.push(99, 0)
        for i in range(128):
            h.push(i % 100, 8)
        self.assertEqual(h.data[2:], b'\x00\x00')
        self.assertNotEqual(h.read()[0], (0, 99))

    def test_packed_sentinel_and_hidden_identity(self):
        bank = PhaseBank()
        for point in (0, 49, 50, 99):
            bank.begin(1 << 7)
            bank.push(point, 7)
            for step in range(300):
                bank.push(step % 100, 8)
            bank.push(point, 7)
            self.assertEqual(bank.read(), {7: (point, point)})


class CausalStudy(unittest.TestCase):
    def test_all_programs_and_requirements(self):
        self.assertEqual((len(set(PROGRAMS)), COUNT), (5408, 5408))
        bits = np.random.default_rng(18).integers(2, size=16, dtype=np.uint8)
        np.testing.assert_array_equal(answers(np.arange(COUNT), bits),
                                      [action(k, bits) for k in range(COUNT)])
        for k, rule in enumerate(PROGRAMS):
            self.assertEqual(REQUIRES[k], sum(1 << j for j in {v//2 for v in rule[:3]}))
            self.assertEqual(int(REQUIRES[k]).bit_count(), 1 if k < 32 else 3)

    def test_selective_shadow_no_retrospective_evidence(self):
        p = Student('ring4')
        d = episode(p)
        self.assertTrue(d.buy)
        self.assertEqual(p.cost['ballots'], 0)
        p.settle(False)
        np.testing.assert_array_equal(p.trial.score, LOG_PRIOR)
        episode(p)
        self.assertEqual(len(p.bank.data), 10)
        self.assertEqual(p.bank.data[0].bit_count(), 4)
        self.assertEqual(p.cost['shadow'], 4)
        visible = p.bank.data[0]
        p.settle(True)
        hidden = (REQUIRES & (255-visible)) != 0
        np.testing.assert_array_equal(p.trial.score[hidden], LOG_PRIOR[hidden])
        self.assertTrue((p.trial.gain[hidden] == 0).all())

    def test_prediction_then_receipt(self):
        p = Student('slots4')
        with self.assertRaises(ValueError):
            p.act('a', (2, 3))
        episode(p)
        for attempt in (p.start, lambda: p.settle(None), lambda: p.settle(0), lambda: p.observe(1, 0)):
            with self.assertRaises(ValueError):
                attempt()
        self.assertEqual(p.cost['paid'], 0)
        p.settle(True)
        self.assertEqual(p.cost['paid'], 1)
        with self.assertRaises(ValueError):
            p.settle(True)

    def test_admission_requires_benefit_and_can_refuse(self):
        p = Student('ring4')
        for _ in range(64):
            d = episode(p)
            self.assertTrue(d.buy)
            r = p.settle(True)
        self.assertEqual((r.operation, p.routes['test']), ('freeze', None))
        self.assertFalse(episode(p).buy)
        p.settle(None)
        self.assertEqual(p.kept(), 0)

    def test_full_old_memory_blocks_novel_candidates(self):
        p = Student('ring4')
        p.order = [5, 6, 3, 7]
        p.trial = Race()
        self.assertEqual(p.layout(), p.kept())
        with self.assertRaises(ArithmeticError):
            p._activate(0)
        q = Student('evict4')
        q.order = p.order.copy()
        q.trial = Race()
        self.assertEqual(q.layout().bit_count(), 4)
        self.assertNotEqual(q.layout(), q.kept())

    def test_unannounced_schedule(self):
        tasks = course(24613)
        self.assertEqual(len(tasks), 17)
        self.assertEqual(sum(len(seq) for _, seq in schedule(tasks, 24613)), 1176)
        marks = {int(REQUIRES[t.code]) for t in tasks if t.group == 'A'}
        self.assertEqual(len(marks), 4)
        for t in tasks:
            if t.group in ('E', 'Z'):
                self.assertTrue(int(REQUIRES[t.code]) & ~sum(marks))
            if t.group == 'X':
                self.assertFalse(int(REQUIRES[t.code]) & ~sum(marks))

    def test_hard_intervention_and_suffix_alias(self):
        rng = random.Random(142)
        for t in (Task('single', 'A', 1), course(24602)[5]):
            tags, pair, rows = intervention(t, rng)
            self.assertEqual(len({tuple(h[32:]) for h, _ in rows}), 1)
            self.assertEqual(sum(y for _, y in rows), len(rows)//2)
            for mode in ('fifo7', 'fifo32'):
                traces = []
                for moves, _ in rows:
                    bank = Bank(mode)
                    bank.begin(0)
                    for p, tag in zip(moves, tags):
                        bank.push(p, tag)
                    traces.append(bytes(bank.data))
                    self.assertEqual(bank.read(), {})
                self.assertEqual(len(set(traces)), 1)
            p = Candidate('phase')
            p.routes[t.key] = t.code
            p._activate(t.code)
            for h, y in rows:
                p.start()
                for point, tag in zip(h, tags):
                    p.observe(point, tag)
                d = p.act(t.key, pair)
                self.assertEqual((d.choice, d.buy, d.cold), (y, False, False))
                p.settle(None)

    def test_marker_distribution_and_delays(self):
        rng = random.Random(990)
        lengths = set()
        for _ in range(24):
            board, tags, _ = opening(rng)
            self.assertEqual(len(board.move_history), len(tags))
            self.assertTrue(all(t == 8 for t in tags[32:]))
            self.assertTrue(all(tags.count(t) == 2 for t in range(8)))
            lengths.add(len(tags))
        self.assertEqual(lengths, {64, 70, 78, 84})

    def test_prior_mass_and_equal_signed_weights(self):
        for active in (0, 7, 23, 133, 255):
            r = Competition(active, True)
            p = np.exp(r.score)
            self.assertAlmostEqual(p.sum(), 1., places=14)
            self.assertAlmostEqual(p[:32].sum(), .4, places=14)
            np.testing.assert_array_equal(p[::2], p[1::2])
            if active.bit_count() >= 3 and active < 255:
                inside = (REQUIRES[32:] & (255-active)) == 0
                self.assertGreater(p[32:][inside].min(), p[32:][~inside].max())

    def test_competition_can_delay_otherwise_valid_choice(self):
        decisions = []
        for strict in (False, True):
            r = Competition(0, strict)
            r.score[0] = np.log(150.)
            r.score[1] = np.log(20.)
            r.gain[0] = 9
            _, decision = r.update(np.array([0, 1]), np.array([0, 1]), 0)
            decisions.append(decision)
        self.assertEqual(decisions, [True, False])


if __name__ == '__main__':
    unittest.main()

