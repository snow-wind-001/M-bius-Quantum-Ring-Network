"""Offline E29 geometric pricing, posterior partitions and paid error accounting."""
from fractions import Fraction
import random
import unittest

import numpy as np

from analysis.reef_cost_bound import expected, minimum
from experiments import dune_study
from mqr.studies.reef_cost import Budget, TARGET, partition, pricing, solve
from mqr.studies.reef_cost_compact import Compact, ask
from test_dune_agent import cue, load_prefix, wedge


def warm(learner):
    x = cue()
    learner.words[x.vector.tobytes()] = 0
    learner.memory.commit(learner.memory.prepare(x.vector, 0))
    u, v = wedge(learner, 'Q')
    learner.credits[u] = (3, -1)
    learner.begin(u, v, x)
    return learner


def game(learner, answer: int, seed: int = 31):
    rng = random.Random(seed)
    actions = []
    for _ in range(2):
        b = dune_study.prefix(rng)
        load_prefix(learner, b)
        for _ in range(16):
            pair = tuple(dune_study.menu(b, rng, 2))
            decision = learner.offer(pair)
            a, buy = decision
            b.play(pair[a])
            learner.push(pair[a])
            move = dune_study.menu(b, rng, 1)[0]
            b.play(move)
            learner.push(move)
            ok = a == dune_study.judge(b.move_history[:-2], pair, answer)
            actions.append((a, buy, ok))
            learner.settle(ok if buy else None)
        b.play(100)
        b.play(100)
        assert b.game_over
    learner.finish()
    return actions


class TestPlanning(unittest.TestCase):
    def test_binary_certification_cost(self):
        """Compare the prefix cost with an independent split recurrence."""
        def cost(weights):
            if len(weights) == 1:
                return 0
            return sum(weights) + min(cost(weights[:j])+cost(weights[j:])
                                      for j in range(1, len(weights)))

        for e in (Fraction(0), Fraction(2, 33), Fraction(1, 2), Fraction(7, 8), Fraction(1)):
            self.assertEqual(minimum(e), cost(sorted([1-e]+[e/7]*7)))
        self.assertEqual(expected(0), minimum(Fraction(4, 66)))
        self.assertEqual(expected(65), Fraction(62,66) + 3*Fraction(4,66))
        with self.assertRaises(ValueError):
            expected(66)

    def test_partition_uses_geometry(self):
        split, probability = partition()
        self.assertEqual(len(split), 65)
        self.assertTrue(np.all((split < 128) & (split >= 0)))
        self.assertAlmostEqual(probability.sum(), 1)
        np.testing.assert_allclose(probability*495000, np.round(probability*495000))

    def test_scalar_recurrence(self):
        """Independent, small-horizon Bellman comparison against every possible truth."""
        plan = solve(3, .7, .2)
        masks, prob = partition()
        for support in (1, 6, 8, 21, 42, 255):
            viable = [k for k in range(8) if support >> k & 1]
            best = 3 if 3 in viable else viable[0]
            for t in (1, 2, 3, 19, 32):
                cost = 0.
                for bitmask, p in zip(masks, prob):
                    yes = int(bitmask) & support
                    f = plan.value[t-1]
                    no = support ^ yes
                    future = min(f[support], plan.mass[support]+f[yes]+f[no])
                    loss = sum(plan.mass[1 << k] for k in viable
                               if ((yes >> k) ^ (yes >> best)) & 1)
                    self.assertEqual(plan.pay(t-1, support, yes), plan.pay(t-1, support, no))
                    cost += p*(future+.2*loss)
                self.assertAlmostEqual(plan.value[t, support], cost, places=10)

    def test_risk_and_terminal(self):
        plan = pricing(1, .85)
        self.assertLessEqual(plan.conditional, TARGET)
        self.assertTrue(plan.pay(0, 0b111, 1))
        self.assertFalse(plan.pay(0, 0b111, 0))
        self.assertEqual(plan.value[0, 255], 64.)
        self.assertAlmostEqual(plan.mean_errors, .15*plan.conditional)
        with self.assertRaises(ValueError):
            plan.pay(32, 3, 1)
        with self.assertRaises(ValueError):
            plan.pay(0, 2, 1)
        with self.assertRaises(ValueError):
            solve(1, 1, 1)

    def test_advance_only_on_paid_certificate(self):
        s = warm(Budget())
        self.assertEqual(s.k, 7)
        self.assertEqual(s.probability, .7)
        s.finish()
        self.assertEqual(s.trials, [0, 0, 0])
        learned = warm(Budget())
        game(learned, learned.k)
        self.assertEqual(learned.trials, [1, 0, 0])
        self.assertEqual(learned.wins, [1, 0, 0])

    def test_active_queue_and_table(self):
        for model, prefix in ((Budget, 'budget'), (Compact, 'compact')):
            rows = [game(warm(model(prefix+suffix)), 1) for suffix in ('', '_queue', '_table')]
            self.assertEqual(rows[0], rows[1])
            self.assertEqual(rows[0], rows[2])


class TestCompact(unittest.TestCase):
    def test_turn_boundaries(self):
        self.assertFalse(ask(0, 12, 8, 3, True))
        self.assertTrue(ask(0, 13, 8, 3, True))
        self.assertTrue(ask(1, 1, 8, 3, True))
        self.assertFalse(ask(-6, 24, 8, 1, True))
        self.assertTrue(ask(-6, 25, 8, 1, True))
        self.assertFalse(ask(6, 32, 8, 0, True))
        self.assertTrue(ask(0, 1, 8, 1, False))
        with self.assertRaises(ValueError):
            ask(1, 0, 8, 3, True)

    def test_derived_errors_match_hidden_verdicts(self):
        for k in range(8):
            s = warm(Compact())
            history = game(s, k, 423+k)
            self.assertEqual(s.mask, 1 << k)
            mistakes = sum(not ok for _, _, ok in history)
            self.assertEqual(s.trace[-1][3], mistakes)
            self.assertEqual(s.paid, sum(pay for _, pay, _ in history))
            expected = max(-6, min(6, 2*mistakes-5))
            self.assertEqual(s.debt, expected if s.k != k else 0)

    def test_unresolved_never_counted(self):
        s = warm(Compact())
        s.debt = 2
        s.errors[0] = 31
        s.finish()
        self.assertEqual(s.debt, 2)
        self.assertIsNone(s.trace[-1][3])

    def test_pending_action_stays_causal(self):
        s = warm(Compact())
        b = dune_study.prefix(random.Random(43))
        load_prefix(s, b)
        pair = tuple(dune_study.menu(b, random.Random(77), 2))
        s.offer(pair)
        with self.assertRaises(ValueError):
            s.offer(pair)
        with self.assertRaises(ValueError):
            s.finish()
        self.assertFalse(s.trace)
        self.assertEqual(s.debt, 0)
        self.assertEqual(s.paid, 0)


if __name__ == '__main__':
    unittest.main()
