"""Finite-domain certification, causality, fault rejection and real E14 archive checks."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.stride_arena import draw
from mqr.go import GoBoard
from mqr.studies.jetty_retire import Actions, Stream, certify, distil, gate, linear, project
from mqr.studies.relay_student import design


class JettyRetireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(20112)
        cls.event = rng.normal(size=(2, 100, 3))
        cls.w = np.zeros((16, 4))
        cls.w[0] = rng.normal(size=4)*.1
        for i in range(4):
            j = 1+3*(i % 2)
            cls.w[j:j+3, i] = rng.normal(size=3)
        cls.follow = [(k % 4, b) for k, b in enumerate(rng.normal(size=12)*.5)]
        cls.p = project(cls.event, cls.w, cls.follow)
        cls.f = distil(cls.p)
        cls.direct = linear(cls.p, cls.event.astype('<f8').tobytes(), cls.w, cls.follow)
        cls.panels = ([draw(21001).moves], [draw(21002, 8).moves])
        cls.exam = draw(21003, 24).moves

    def teacher(self, x):
        a = self.event[0, x[:, 2:20:4]]-self.event[0, x[:, :20:4]]
        b = self.event[1, x[:, 3:20:4]]-self.event[1, x[:, 1:20:4]]
        dense = design(np.stack((a, b), axis=2).reshape(-1, 2, 3)) @ self.w
        raw = dense.reshape(len(x), 5, 4)
        old = np.stack([raw[:, 0, j]+bias for j, bias in self.follow], axis=1)
        return Actions(np.where(raw >= 0, 1, -1), np.where(old >= 0, 1, -1))

    def test_independent_source_and_stream_memory(self):
        reference = self.teacher(self.exam)
        for f in (self.f, self.direct):
            active, proof = gate(self.p, f, self.teacher, self.panels, 100000)
            self.assertTrue(proof['retire'])
            self.assertIs(active, f)
            self.assertTrue(all(type(b) is bytes for b in vars(f).values()))
            stream = Stream(active, 32)
            for t, tick in enumerate(self.exam.T):
                x = tick.copy()
                stream.push(x)
                x.fill(0)
                state = sum(a.nbytes for a in vars(stream).values() if isinstance(a, np.ndarray))
                self.assertEqual(state, 32*(6 if t < 19 else 4))
            got = stream.finish()
            np.testing.assert_array_equal(got.atoms, reference.atoms)
            np.testing.assert_array_equal(got.follow, reference.follow)
            np.testing.assert_array_equal(f.predict(self.exam[:, :20]).atoms, got.atoms)
            with self.assertRaises(RuntimeError):
                stream.finish()

    def test_even_one_missing_pair_is_rejected(self):
        damaged = replace(self.f, exceptions=self.f.exceptions[4:])
        self.assertEqual(certify(self.p, damaged)['pairs_changed'], 1)
        self.assertIsNone(gate(self.p, damaged, self.teacher, self.panels, 100000)[0])
        self.assertFalse(certify(self.p, replace(self.f, exceptions=b''))['passed'])

    def test_nonseparable_or_tied_source_fails_despite_clean_panels(self):
        for kind in ('tie', 'cross'):
            w = self.w.copy()
            if kind == 'tie':
                w[:, 0] = 0.
            else:
                w[-1, 0] = 10.
            p = project(self.event, w, self.follow)
            f = distil(p)
            chosen, proof = gate(p, f, f.predict, self.panels, 100000)
            self.assertIsNone(chosen)
            self.assertFalse(proof['passed'])
            self.assertGreater(proof['insufficient'], 0)
            self.assertTrue(all(not g['atoms'] and not g['follow'] for g in proof['panels']))

    def test_roll_back_on_monitor_drift_or_insufficient_storage_savings(self):
        def alter(x):
            y = self.teacher(x)
            y.follow[0, -1] *= -1
            return y
        self.assertIsNone(gate(self.p, self.f, alter, self.panels, 100000)[0])
        self.assertIsNone(gate(self.p, self.f, self.teacher, self.panels, self.f.size)[0])
        for bad in ((self.panels[0], self.panels[0]), (self.panels[1], [])):
            with self.assertRaises(ValueError):
                gate(self.p, self.f, self.teacher, bad, 100000)

    def test_outside_contract_is_not_silently_truncated(self):
        for f in (self.f, self.direct):
            with self.assertRaises(RuntimeError):
                f.predict(self.exam[:, :19])
            x = self.exam.copy()
            x[0, 2] = x[0, 0]
            with self.assertRaises(ValueError):
                f.predict(x)
            x = self.exam.copy()
            x[0, -1] = 100
            with self.assertRaises(ValueError):
                f.predict(x)
        with self.assertRaises(ValueError):
            project(self.event, self.w, self.follow[:-1])

    def test_real_cohort_when_present(self):
        path = Path(__file__).parent/'analysis/results/jetty_retire.json'
        if not path.exists():
            self.skipTest('Optional E14 archives absent')
        data = json.loads(path.read_text())
        plan = path.parents[1]/'jetty_retire_plan.md'
        self.assertEqual(sha256(plan.read_bytes()).hexdigest(), data['plan'])
        self.assertEqual([r['seed'] for r in data['students']], list(range(15301, 15333)))
        self.assertEqual(len({r['event'] for r in data['students']}), 1)
        self.assertEqual(data['totals']['retired']['n'], 28)
        for r in data['students']:
            self.assertFalse(r['broken']['passed'])
            self.assertEqual(r['completed'], 32*8*32)
            self.assertEqual(r['certificate']['retire'], r['direct_check']['retire'])
            for method in ('active', 'direct'):
                for key in ('atom', 'old', 'rules', 'current'):
                    self.assertEqual(r['totals'][method][key]['drift'], 0)
            if not r['certificate']['retire']:
                pair = r['counterexample']
                self.assertEqual(pair['reference'], [-1, 1])
                self.assertEqual(len(set(pair['translated'])), 1)
                c = pair['color']
                self.assertEqual(pair['moves'][0][c:4:2], pair['moves'][1][c:4:2])
                for row in pair['moves']:
                    board = GoBoard(10)
                    for point in row:
                        self.assertFalse(board.play(point).captures)


if __name__ == '__main__':
    unittest.main()

