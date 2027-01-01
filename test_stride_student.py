"""Offline tests for E11 interleaving, paid identification and protected deployment."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.relay_student import Query
from mqr.studies.stride_language import bodies
from mqr.studies.stride_student import (
    ARMS, INCIDENCE, K, PAIRS, Candidate, Student, code_row, key, products,
    required, structure, value,
)
from test_compose_coach import invalid_queries
from test_compose_student import QUERIES as Q
from test_orbit_student import student as previous


def make_student(mode: str = "factor") -> Student:
    parent = previous("compact")
    parent.stored = {0, 1, 2}
    return Student(parent, mode)


def code(i: int, j: int) -> int:
    return PAIRS.tolist().index([i, j])+1


def observation(seed: int, index: int, target: int) -> tuple:
    """Synthetic old atoms with a balanced two-row monitor on a known signed product."""
    bits = np.random.default_rng([seed, index]).choice([-1, 1], size=(32, 5, 4))
    ids = np.array([3, 21])
    flat = bits.reshape(-1, 20)
    i, j = PAIRS[abs(target)-1]
    if index >= 8:
        flat[ids, j] = np.array([1, -1])*flat[ids, i]*np.sign(target)
    truth = np.sign(target)*flat[:, i]*flat[:, j]
    return bits, ids, truth


def teach_one(s: Student, pair: tuple[int, int], target: int, offset: int,
              index: int, *, invert: bool = False) -> dict:
    bits, lottery, y = observation(11060+offset, index, target)
    q = Q[offset+int(index >= 8)]
    text = bodies("P" if index >= 8 else "T", *pair)
    a, ids = s.offer(bits, text, q, lottery)
    truth = -y if index >= 8 and invert else y
    row = s.feedback((a[ids] == truth[ids]).tolist())
    if index >= 8 and len(ids) != 2:
        raise AssertionError("A monitor was skipped")
    return row


def teach(s: Student, pair: tuple[int, int], target: int, offset: int,
          *, invert: bool = False) -> dict:
    rows = [teach_one(s, pair, target, offset, j, invert=invert) for j in range(12)]
    return rows[-1]["decision"]


class PriorTests(unittest.TestCase):
    def test_visible_word_pairs_and_dictionary_no_within_block_product(self) -> None:
        self.assertEqual(K, 160)
        rng = np.random.default_rng(11559)
        bits = rng.choice([-1, 1], (32, 5, 4))
        x = products(bits)
        self.assertEqual(x.shape, (32, 160))
        for index, (i, j) in enumerate(PAIRS, 1):
            self.assertNotEqual(i//4, j//4)
            y = bits[:, i//4, i % 4] * bits[:, j//4, j % 4]
            np.testing.assert_array_equal(value(x, index), y)
            np.testing.assert_array_equal(value(x, -index), -y)
            np.testing.assert_array_equal(code_row(-index), np.r_[INCIDENCE[index-1], -1])
            self.assertEqual(required(index), {i//4, j//4})
        bits[:, 4] = 0
        with self.assertRaises(ValueError):
            value(products(bits), code(0, 16))
        for f in "TPH":
            self.assertEqual(key(bodies(f, 7, 2)), (2, 7))
        for text in ("Bison", "Bison Bison", "Bison Mango Satin", "bisons vs mangoes"):
            self.assertIsNone(key(text))

    def test_permuted_names_and_sign_invariance_of_all_priors(self) -> None:
        pair = (0, 7)
        codes = [code(1, 5), -code(2, 9), code(4, 18)]
        counts = np.zeros((10, 20), dtype=int)
        counts[0, 1] = 5
        counts[7, 5] = 4
        counts[3, 14] = 3
        c = np.column_stack((np.ones(6), np.eye(12)[:6]))
        cue = .8*Q[0].cue+.6*Q[2].cue
        for mode in ARMS:
            p = structure(mode, pair, cue, c, counts, codes)
            self.assertAlmostEqual(float(p.sum()), 1., places=13)
            self.assertTrue(np.all(p >= .05/K))
            np.testing.assert_allclose(p, structure(mode, pair[::-1], cue, c, counts, codes))
            np.testing.assert_allclose(p, structure(mode, pair, cue, c, counts, [-x for x in codes]))
            np.testing.assert_allclose(structure(mode, pair, cue, c, counts, []), 1/K)
        p = structure("factor", pair, cue, c, counts, codes)
        self.assertEqual(int(p.argmax())+1, code(1, 5))
        np.testing.assert_allclose(structure("reset", pair, cue, c, counts, codes), 1/K)
        np.testing.assert_allclose(structure("misalign", pair, cue, c, counts, codes),
                                   structure("factor", (3, 0), cue, c, counts, codes))
        np.testing.assert_allclose(structure("pool", pair, cue, c, counts, codes),
                                   structure("pool", (2, 4), cue, c, counts[::-1], codes))
        # Independent primal ridge calculation for the signed-direction-free cue prior.
        z = c[::2, 1:]
        y = INCIDENCE[np.abs(codes)-1]
        centered = z-z.mean(0)
        w = np.linalg.solve(centered.T @ centered+.001*np.eye(12), centered.T @ (y-y.mean(0)))
        score = (cue-z.mean(0)) @ w + y.mean(0)
        mass = np.exp(8*(INCIDENCE @ score))
        np.testing.assert_allclose(structure("qwen", pair, cue, c, counts, codes),
                                   .95*mass/mass.sum()+.05/K, atol=1e-12, rtol=1e-12)

    def test_candidate_equals_explicit_signed_likelihood_and_monitor_locks_fit(self) -> None:
        rng = np.random.default_rng(1199)
        prior = rng.random(K)
        prior /= prior.sum()
        plus, minus = Candidate(Q[4], prior), Candidate(Q[4], prior)
        mass = np.tile(prior/2, 2)
        for j in range(8):
            x = rng.choice([-1, 1], (2, K))
            y = x[:, 27]
            plus.settle(x, y, {0, 1, 2}, .1)
            minus.settle(x, -y, {0, 1, 2}, .1)
            for row, label in zip(x, y):
                mass *= np.where(np.r_[row, -row] == label, .98, .02)
                mass /= mass.sum()
            self.assertAlmostEqual(plus.confidence, float(mass.max()), places=12)
            self.assertEqual(plus.code, int(mass.argmax() % K+1)*(1 if mass.argmax() < K else -1))
            self.assertEqual(plus.code, -minus.code)
            self.assertEqual(plus.stop, minus.stop)
            self.assertAlmostEqual(plus.confidence, minus.confidence, places=12)
        locked = (plus.code, plus.local, plus.confidence, plus.n)
        corr = plus.corr.copy()
        for _ in range(4):
            plus.settle(x, -y, {0, 1, 2, 3, 4}, -.1)
        self.assertEqual((plus.code, plus.local, plus.confidence, plus.n), locked)
        np.testing.assert_array_equal(corr, plus.corr)
        self.assertEqual(plus.correct, 0)


class OnlineStudentTests(unittest.TestCase):
    def test_interleaved_prefixes_have_separate_posteriors_and_charge_only_requested(self) -> None:
        s = make_student()
        a, b = (0, 1), (0, 2)
        first, second = code(0, 4), -code(0, 12)
        for j in range(11):
            teach_one(s, a, first, 4, j)
            before = deepcopy(s.attempts[a])
            teach_one(s, b, second, 6, j)
            after = s.attempts[a]
            self.assertEqual((after.j, after.n, after.code), (j+1, before.n, before.code))
            np.testing.assert_array_equal(before.corr, after.corr)
            self.assertFalse(s.ledger)
        with self.assertRaises(RuntimeError):
            s.fork()
        snapshot = deepcopy(s.attempts[b])
        first_info = teach_one(s, a, first, 4, 11)["decision"]
        self.assertEqual((first_info["code"], first_info["action"]), (first, "reuse"))
        self.assertEqual(s.codes, [first])
        np.testing.assert_array_equal(snapshot.log_prior, s.attempts[b].log_prior)
        np.testing.assert_array_equal(snapshot.corr, s.attempts[b].corr)
        old = s.w @ s.c.T
        second_info = teach_one(s, b, second, 6, 11)["decision"]
        self.assertEqual((second_info["code"], second_info["action"]), (second, "expand"))
        self.assertEqual(s.stored, {0, 1, 2, 3})
        self.assertEqual(s.paid, first_info["paid"]+second_info["paid"])
        self.assertEqual(s.counts.sum(), 8)
        self.assertFalse(s.attempts)
        self.assertLessEqual(s.check(), 1e-8)
        np.testing.assert_allclose(s.w @ s.c[:2].T, old, rtol=0, atol=1e-10)
        wake = teach(s, (1, 3), code(4, 8), 8)
        self.assertEqual(wake["action"], "wake")
        self.assertEqual(s.awake, {1, 2})

    def test_acquisition_early_stop_empty_receipts_and_fixed_monitor(self) -> None:
        s = make_student()
        pair, target = (0, 1), code(0, 4)
        # A concentrated unsigned prior still needs feedback for the direction.
        s.codes = [target]
        s.counts[0, 0] = s.counts[1, 4] = 10
        s.c = np.stack([np.r_[1., q.cue] for q in Q[6:8]])
        s.w = (np.linalg.pinv(s.c) @ np.tile(code_row(target), (2, 1))).T
        s.bindings[(4, 5)] = 0
        for j in range(12):
            bits, order, truth = observation(1001, j, -target)
            a, ids = s.offer(bits, bodies("P" if j >= 8 else "T", *pair),
                             Q[4+int(j >= 8)], order)
            if j == 0:
                self.assertEqual(len(ids), 2)
                self.assertTrue(np.all(a == 1))
            if j >= 8:
                np.testing.assert_array_equal(ids, order)
            if not len(ids):
                with self.assertRaises(ValueError):
                    s.feedback([True])
            report = s.feedback((a[ids] == truth[ids]).tolist())
        self.assertLess(s.paid, 24)
        self.assertEqual(report["decision"]["paid"], s.paid)
        self.assertEqual(report["decision"]["code"], -target)
        self.assertEqual(report["decision"]["hit"], 8)

    def test_rejection_and_projection_failure_do_not_mutate_registered_behaviour(self) -> None:
        s = make_student()
        teach(s, (0, 1), code(0, 4), 4)
        snapshot = deepcopy(s)
        fail = teach(s, (0, 2), -code(0, 12), 6, invert=True)
        self.assertEqual((fail["action"], fail["code"]), ("freeze", 0))
        self.assertIn("monitor", fail["reasons"])
        with patch("mqr.studies.stride_student.orthogonal_fit", side_effect=ArithmeticError("bad fit")):
            reject = teach(s, (2, 3), -code(0, 12), 6)
        self.assertEqual((reject["action"], reject["reasons"]), ("freeze", ["protection"]))
        self.assertEqual(s.paid, snapshot.paid+fail["paid"]+reject["paid"])
        self.assertEqual((s.codes, s.bindings, s.stored, s.awake),
                         (snapshot.codes, snapshot.bindings, snapshot.stored, snapshot.awake))
        for name in ("w", "c", "counts"):
            np.testing.assert_array_equal(getattr(s, name), getattr(snapshot, name))
        self.assertEqual(s.read((2, 3), Q[6]), 0)
        with self.assertRaises(ValueError):
            teach_one(s, (0, 2), -code(0, 12), 6, 0)

    def test_served_projection_alias_lookup_and_parent_dispatch(self) -> None:
        s = make_student()
        pair = (0, 1)
        target = code(0, 4)
        teach(s, pair, target, 4)
        bits, _, expected = observation(1171, 1, target)
        frame = SimpleNamespace(bits=bits, old=object())
        for family, q in zip(("T", "P", "H"), Q[4:7]):
            np.testing.assert_array_equal(s.answer(frame, bodies(family, *pair), q), expected)
        np.testing.assert_array_equal(s.answer(frame, bodies("H", 4, 7), Q[4]), np.zeros(32))
        with patch.object(s.parent, "respond", return_value=expected) as previous_call:
            np.testing.assert_array_equal(s.answer(frame, "Old question", Q[0]), expected)
            previous_call.assert_called_once()
            old, q, text = previous_call.call_args.args
            self.assertIs(old, frame.old)
            np.testing.assert_array_equal(q.cue, Q[0].cue)
            self.assertEqual((q.bias, q.scale, text), (Q[0].bias, Q[0].scale, "Old question"))
        # Change only the P projection. Its action must follow the actual matrix.
        altered = np.stack([code_row(target), code_row(-target)])
        s.w = (np.linalg.pinv(s.c) @ altered).T
        np.testing.assert_array_equal(s.answer(frame, bodies("P", *pair), Q[5]), -expected)
        np.testing.assert_array_equal(s.answer(frame, bodies("H", *pair), Q[6]), expected)
        with self.assertRaises(ArithmeticError):
            s.check()

    def test_fork_copies_all_mutable_trial_state_and_keeps_protected_paths(self) -> None:
        s = make_student()
        teach(s, (0, 1), code(0, 4), 4)
        retained = s.w.copy()
        child = s.fork()
        teach(child, (0, 2), -code(0, 12), 6)
        child.ledger[(0, 1)]["reasons"].append("child-only note")
        self.assertEqual(s.ledger[(0, 1)]["reasons"], [])
        self.assertEqual(s.stored, {0, 1, 2})
        self.assertEqual(len(s.codes), 1)
        self.assertEqual(s.counts.sum(), 4)
        self.assertNotEqual(child.paid, s.paid)
        self.assertFalse(np.shares_memory(s.counts, child.counts))
        np.testing.assert_array_equal(s.w, retained)
        child.stored.remove(3)
        with self.assertRaises(ArithmeticError):
            child.check()
        s.check()

    def test_bad_requests_must_fail_before_ledger_or_rng_changes(self) -> None:
        s = make_student()
        bits, lottery, y = observation(11123, 0, code(0, 4))
        text = bodies("T", 0, 1)
        for invalid in (bits[:31], bits.reshape(32, 20), bits*0, bits.astype(bool),
                        bits.astype(complex), bits.tolist()):
            with self.assertRaises(ValueError):
                s.offer(invalid, text, Q[4], lottery)
        for bad in (np.array([1, 1]), np.array([-1, 5]), lottery.astype(float),
                    np.array([0, 32]), lottery[::-1], lottery[:1], lottery.tolist()):
            with self.assertRaises(ValueError):
                s.offer(bits, text, Q[4], bad)
        for invalid in ("Unrecognized", "Bison Mango Satin", None, 1):
            with self.assertRaises(ValueError):
                s.offer(bits, invalid, Q[4], lottery)
        for q in invalid_queries()+[Query(Q[4].cue, 1., 1.)]:
            with self.assertRaises(ValueError):
                s.offer(bits, text, q, lottery)
        self.assertFalse(s.attempts)
        self.assertIsNone(s.pending)
        a, ids = s.offer(bits, text, Q[4], lottery)
        correct = (a[ids] == y[ids]).tolist()
        a[:] *= -1
        ids[:] = 0
        bits[:] *= -1
        with self.assertRaises(RuntimeError):
            s.fork()
        with self.assertRaises(ValueError):
            s.offer(bits, text, Q[4], lottery)
        for malformed in ([], correct+[True], tuple(correct), [0, 1], [np.bool_(True)]*2):
            with self.assertRaises(ValueError):
                s.feedback(malformed)
            self.assertEqual(s.paid, 0)
        s.feedback(correct)
        self.assertEqual(s.paid, 2)
        self.assertEqual(s.attempts[(0, 1)].corr[code(0, 4)-1], 2)
        with self.assertRaises(RuntimeError):
            s.feedback(correct)
        with self.assertRaises(ValueError):
            s.offer(bits, text, Q[5], lottery)
        self.assertIsNone(s.pending)
        self.assertEqual(s.attempts[(0, 1)].j, 1)

    def test_invalid_alias_query_and_constructor(self) -> None:
        s = make_student()
        teach(s, (0, 1), code(0, 4), 4)
        frame = SimpleNamespace(bits=observation(1101, 2, code(0, 4))[0])
        for q in invalid_queries():
            with self.assertRaises(ValueError):
                s.answer(frame, bodies("T", 0, 1), q)
        for mode in ("unknown", None):
            with self.assertRaises(ValueError):
                Student(s.parent, mode)
        parent = deepcopy(s.parent)
        parent.busy = True
        with self.assertRaises(ValueError):
            Student(parent, "factor")
        parent.busy = False
        parent.stored.remove(2)
        with self.assertRaises(ValueError):
            Student(parent, "factor")


if __name__ == "__main__":
    unittest.main()
