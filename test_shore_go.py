"""Offline invariants for E19 physical growth, causal payments, and blind probes."""

import random
import unittest

from experiments.shore_go import BANDS, intervention, tasks
from experiments.shore_go_wake import GapWake
from mqr.studies.shore_go import Evidence, Expanding, State, decide, mask


def episode(student, key="q", moves=range(32)):
    student.start()
    for p in moves:
        student.observe(p)
    return student.offer(key, (0, 99))


class ShoreGoTest(unittest.TestCase):
    def test_physical_slots_and_queue(self) -> None:
        for size in (8, 16, 32):
            ring, queue = State(size), State(size, True)
            for state in (ring, queue):
                self.assertEqual(sum(len(b) * b.itemsize for b in state.banks), size)
                for p in range(32):
                    state.observe(p)
                self.assertEqual([t for bank in state.banks for t in bank],
                                 list(range(32, 32 - size, -1)))
            self.assertEqual(ring.votes((3, 75)), queue.votes((3, 75)))
            ring.start()
            with self.assertRaises(ValueError):
                ring.votes((3, 75))

    def test_counterfactual_interventions(self) -> None:
        rng = random.Random(19313)
        for g, (lo, _) in BANDS.items():
            for task in tasks(19313)[g]:
                a, b, pair = intervention(task, rng)
                self.assertEqual(a.position_key(), b.position_key())
                self.assertEqual(a.legal_moves(), b.legal_moves())
                self.assertEqual(a.move_history[32-lo:], b.move_history[32-lo:])
                self.assertEqual(sum(x != y for x, y in zip(a.move_history, b.move_history)), 2)
                self.assertNotEqual(task.label(a.move_history, pair), task.label(b.move_history, pair))

    def test_shadow_cannot_vote_or_backfill(self) -> None:
        student = Expanding("grow")
        old = Evidence(width=8, viable=1)
        student.ledger["q"] = old
        offer = episode(student)
        self.assertEqual(student.state.width, 8)
        student.settle(False)
        self.assertTrue(offer.buy)
        self.assertEqual(student.paid, 1)
        self.assertEqual(student.deployed, 8)
        self.assertEqual(student.state.width, 16)
        self.assertEqual(student.state.filled, 0)
        with self.assertRaises(ValueError):
            student.state.votes((0, 99))
        shadow = Evidence(width=16, viable=1 << 16)
        self.assertEqual(decide(shadow, mask(16), 8), 0)
        self.assertEqual(decide(shadow, mask(16), 16), 1)

    def test_six_new_bits_and_real_improvement(self) -> None:
        student = Expanding("grow")
        student.state.resize(16)
        student.ledger["q"] = Evidence(width=16, viable=1 << 17)
        for i in range(6):
            offer = episode(student)
            self.assertEqual(offer.choice, 0)
            student.settle(False)
            self.assertEqual(student.deployed, 8 if i < 5 else 16)
        self.assertEqual(student.ledger["q"].saved, 17)
        self.assertEqual(student.paid, 6)
        no_gain = Expanding("grow")
        no_gain.state.resize(16)
        no_gain.ledger["q"] = Evidence(width=16, viable=1 << 16)
        for _ in range(8):
            episode(no_gain)
            no_gain.settle(True)
        self.assertEqual(no_gain.deployed, 8)

    def test_no_missing_or_duplicate_receipts(self) -> None:
        student = Expanding("small")
        episode(student)
        with self.assertRaises(ValueError):
            student.settle(None)
        student.settle(True)
        with self.assertRaises(ValueError):
            student.settle(True)
        student.ledger["known"] = Evidence(saved=0)
        self.assertFalse(episode(student, "known").buy)
        with self.assertRaises(ValueError):
            student.settle(False)
        student.settle(None)
        self.assertEqual(student.paid, 1)

    def test_wake_needs_a_new_prefix(self) -> None:
        student = Expanding("grow")
        student.owned = 32
        student.ledger["deep"] = Evidence(saved=63)
        cold = episode(student, "deep")
        self.assertTrue(cold.cold)
        self.assertEqual(student.state.width, 8)
        student.settle(None)
        self.assertEqual(student.state.width, 32)
        self.assertEqual(student.state.filled, 0)
        self.assertFalse(episode(student, "deep").cold)
        student.settle(None)
        self.assertEqual(student.paid, 0)

    def test_prewake_charged_even_on_a_false_alarm(self) -> None:
        student = GapWake(True)
        student.owned = 32
        student.streak = student.last_gap = 7
        student.ledger["short"] = Evidence(saved=0)
        episode(student, "short")
        self.assertEqual(student.state.width, 32)
        student.settle(None)
        self.assertEqual(student.state.width, 8)
        self.assertEqual(student.cost["resident_slots"], 32)
        self.assertEqual(student.cost["useful"], 0)

    def test_probe_cannot_update_or_unlock_a_student(self) -> None:
        student = Expanding("grow")
        student.ledger["q"] = Evidence(saved=55)
        self.assertEqual(student.diagnostic("q", mask(32)), 0)
        self.assertEqual(student.diagnostic("q", mask(32), recall=True), 1)
        self.assertEqual(student.diagnostic("other", mask(32)), 0)
        self.assertEqual(set(student.ledger), {"q"})
        self.assertEqual(student.state.width, 8)
        self.assertFalse(student.events)


if __name__ == "__main__":
    unittest.main()

