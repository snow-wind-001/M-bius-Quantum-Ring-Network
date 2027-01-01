"""Independent E18 routing audit, with an offline stand-in for semantic logits."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from analysis.sail_theory import MASKS, PAIR, opening, probe
from experiments import sound_route
from experiments.sound_play import REQUESTS, SHIFTS, course
from mqr.studies.sound_route import Routed, Selector


def semantic(text: str) -> SimpleNamespace:
    return SimpleNamespace(logit=.2)


def position(student: Routed, mask: int) -> None:
    student.clear_board()
    for move in opening(mask):
        student.observe(move)


def learn(student: Routed, item: tuple, code: int) -> None:
    """Present legal calibration positions and settle post-action receipts."""
    for mask in MASKS[:7]:
        position(student, mask)
        move = student.offer(*item, PAIR)
        student.observe(PAIR[move.choice])
        student.observe(77)
        gold = (probe(mask) >> code) & 1
        student.settle(move.choice == gold if move.buy else None)
    if student.book[item].saved != code:
        raise AssertionError('Expected a seven-position clean certificate')


def latent_oracle(evidence: dict) -> dict:
    """Sum over all 2^M latent modifier labels, separately for each prevalence."""
    names = tuple(evidence)
    total = Fraction()
    positive = dict.fromkeys(names, Fraction())
    for prevalence in (Fraction(1, 50), Fraction(1, 2), Fraction(49, 50)):
        for labels in product((False, True), repeat=len(names)):
            mass = Fraction(1)
            for mod, shared in zip(names, labels, strict=True):
                first, *rest = evidence[mod].values()
                mass *= prevalence if shared else 1-prevalence
                for value in rest:
                    prob = Fraction(47, 50) if value == first else Fraction(3, 350)
                    mass *= prob if shared else Fraction(1, 8)
            total += mass
            for mod, shared in zip(names, labels, strict=True):
                if shared:
                    positive[mod] += mass
    return {name: float(p/total) for name, p in positive.items()}


class SelectionTests(unittest.TestCase):
    def test_per_modifier_odds_sleep_and_wake(self) -> None:
        gate = Selector('separate')
        gate.add('m', 'a', 7)
        self.assertEqual(gate.scores, {'m': .5})
        self.assertEqual(gate.active, {})
        gate.add('m', 'b', 7)
        self.assertAlmostEqual(gate.scores['m'], 7.52/8.52)
        first = gate.active['m'].copy()
        matrix = np.eye(8)[first]
        np.testing.assert_array_equal(matrix.T @ matrix, np.eye(8))
        self.assertEqual(first.tolist(), [7, 0, 1, 2, 3, 4, 5, 6])
        gate.add('m', 'c', 3)
        self.assertNotIn('m', gate.active)
        self.assertIn('m', gate.owned)
        gate.add('m', 'd', 7)
        self.assertNotIn('m', gate.active)
        gate.add('m', 'e', 7)
        np.testing.assert_array_equal(first, gate.active['m'])
        self.assertEqual(gate.events, [('m', 'activate'), ('m', 'sleep'), ('m', 'wake')])
        self.assertEqual(gate.owned, {'m'})

    def test_duplicate_root_is_not_independent_evidence(self) -> None:
        gate = Selector('pooled')
        for value in range(8):
            gate.add('m', 'x', value)
        self.assertEqual(gate.evidence, {'m': {'x': 0}})
        self.assertEqual(gate.balances, {'m': 0.})
        self.assertEqual(gate.events, [])

    def test_cross_modifier_score_matches_full_enumeration(self) -> None:
        gate = Selector('pooled')
        observations = [('m', 'a', 5), ('n', 'a', 0), ('m', 'b', 5), ('n', 'c', 3),
                        ('x', 'c', 3), ('x', 'd', 3), ('m', 'e', 1)]
        for m, r, d in observations:
            gate.add(m, r, d)
            expected = latent_oracle(gate.evidence)
            for key, value in expected.items():
                self.assertAlmostEqual(gate.scores[key], value, places=13)
                self.assertEqual(key in gate.active, value >= .85 and len(gate.evidence[key]) >= 2)

    def test_strong_cross_modifier_prior_still_requires_new_root(self) -> None:
        for mode in ('pooled', 'strict', 'early', 'early_strict'):
            gate = Selector(mode)
            for j in range(3):
                gate.add(str(j), 'x', j)
                gate.add(str(j), 'y', j)
            gate.add('new', 'x', 6)
            self.assertGreater(gate.scores['new'], .9)
            self.assertEqual('new' in gate.active, mode in ('early', 'early_strict'))
            gate.add('new', 'y', 6)
            self.assertIn('new', gate.active)

    def test_other_words_can_sleep_and_wake_a_validated_readout(self) -> None:
        gate = Selector('pooled')
        for name, second in (('m', 4), ('n', 5), ('x', 4)):
            gate.add(name, 'a', 4)
            gate.add(name, 'b', second)
            self.assertEqual(gate.evidence['m'], {'a': 4, 'b': 4})
            self.assertEqual('m' in gate.active, name != 'n')
        self.assertEqual([event for m, event in gate.events if m == 'm'],
                         ['activate', 'sleep', 'wake'])
        self.assertGreater(gate.scores['m'], .85)

    def test_always_never_are_explicit_controls(self) -> None:
        for mode in ('always', 'never'):
            gate = Selector(mode)
            for j in range(8):
                gate.add('k', str(j), j)
                self.assertEqual('k' in gate.active, mode == 'always')
        with self.assertRaises(ValueError):
            Selector('bad')
        for bad in (8, -1, True, None):
            with self.assertRaises(ValueError):
                Selector('separate').add('k', 'x', bad)


class RoutedTests(unittest.TestCase):
    def test_saved_rule_overrides_conflicting_prior_in_all_policies(self) -> None:
        # Same three-vote conflict as the original shared-branch regression.
        item = ('near', 'hill', '')
        for policy in sound_route.POLICIES:
            pupil = Routed(semantic, policy)
            pupil.polarity['near'] = 1
            pupil.address['hill'] = pupil.exact['hill', ''] = 0
            learn(pupil, item, 6)
            self.assertEqual(pupil.components(item), (0, 1))
            self.assertEqual(pupil.book[item].wins[6]-pupil.book[item].wins[1], 3)
            np.testing.assert_array_equal(pupil.belief(item), np.eye(16)[6])
            for m in MASKS:
                position(pupil, m)
                action = pupil.offer(*item, PAIR)
                self.assertFalse(action.buy)
                self.assertEqual(action.choice, probe(m) >> 6 & 1)
                pupil.settle(None)
            self.assertEqual(pupil.paid, 7)

    def test_no_proposal_before_base_is_known(self) -> None:
        pupil = Routed(semantic)
        learn(pupil, ('near', 'hill', 'amber'), 4)
        self.assertFalse(pupil.router.evidence)
        learn(pupil, ('near', 'hill', ''), 12)
        self.assertEqual(pupil.router.evidence, {'amber': {'hill': 4}})
        self.assertFalse(pupil.router.active)
        learn(pupil, ('near', 'wind', ''), 2)
        learn(pupil, ('near', 'wind', 'amber'), 10)
        self.assertEqual(pupil.router.evidence['amber'], {'hill': 4, 'wind': 4})
        self.assertIn('amber', pupil.router.active)

    def test_active_root_exact_override_and_imported_usage(self) -> None:
        for policy in ('pooled', 'strict', 'early', 'early_strict'):
            pupil = Routed(semantic, policy, learned={'wind': 6})
            pupil.router.add('amber', 'a', 4)
            pupil.router.add('amber', 'b', 4)
            pupil.polarity['near'] = 0
            item = ('near', 'wind', 'amber')
            self.assertEqual(pupil.components(item), (2, 0))
            self.assertEqual(pupil.hint(item), None if policy in ('strict', 'early_strict') else 4)
            position(pupil, 1)
            self.assertTrue(pupil.offer(*item, PAIR).buy)
            pupil.decline()
            self.assertEqual(pupil.counters['amber'], [1, 1, 1])
            pupil.exact['wind', 'amber'] = 7
            self.assertEqual(pupil.components(item), (7, 0))
            pupil.offer(*item, PAIR)
            pupil.decline()
            self.assertEqual(pupil.counters['amber'], [2, 2, 1])
            self.assertEqual(pupil.paid, 0)
            self.assertEqual(pupil.router.evidence['amber'], {'a': 4, 'b': 4})

    def test_inactive_prevents_unseen_reuse_but_keeps_exact_mapping(self) -> None:
        pupil = Routed(semantic, 'never', learned={'wind': 6})
        pupil.shifts['amber'] = 2
        self.assertEqual(pupil.components(('near', 'wind', 'amber')), (None, None))
        pupil.exact['wind', 'amber'] = 4
        self.assertEqual(pupil.components(('near', 'wind', 'amber')), (4, None))

    def test_unpaid_and_malformed_receipts_cannot_create_witnesses(self) -> None:
        pupil = Routed(semantic)
        position(pupil, 2)
        pupil.offer('near', 'hill', 'm', PAIR)
        with self.assertRaises(ValueError):
            pupil.settle(None)
        with self.assertRaises(ValueError):
            pupil.offer('near', 'hill', 'm', PAIR)
        pupil.decline()
        self.assertEqual(pupil.router.evidence, {})
        self.assertFalse(pupil.changes)


class CourseTests(unittest.TestCase):
    def test_mixed_truth_only_changes_overridden_words(self) -> None:
        seed = sound_route.SEEDS[0]
        mixed, order, hold = course(seed, 'mixed')
        shared = {SHIFTS[j] for j in random.Random(seed+18880000).sample(range(8), 4)}
        self.assertEqual(len(shared), 4)
        for domain in ('cyclic', 'irregular'):
            other, schedule, panel = course(seed, domain)
            self.assertEqual(order, schedule)
            for tasks, controls in zip(mixed+[hold], other+[panel], strict=True):
                for t, u in zip(tasks, controls, strict=True):
                    self.assertEqual(t.key, u.key)
                    if not t.key[-1] or ((t.key[-1] in shared) == (domain == 'cyclic')):
                        self.assertEqual(t, u)

    def test_end_to_end_events_and_actual_uses(self) -> None:
        seed = sound_route.SEEDS[0]
        data = {s: semantic(s) for pair in REQUESTS for s in pair}
        with patch.object(sound_route, 'language', return_value=data):
            _, _, rows = sound_route.run((seed, 'mixed'))
        self.assertEqual(set(rows), set(sound_route.POLICIES))
        shared = {SHIFTS[j] for j in random.Random(seed+18880000).sample(range(8), 4)}
        for row in rows.values():
            active, owned = set(), set()
            for op, event in row['events']:
                if event == 'sleep':
                    active.remove(op)
                else:
                    self.assertNotIn(op, active)
                    self.assertEqual(event, 'wake' if op in owned else 'activate')
                    active.add(op)
                    owned.add(op)
            self.assertEqual(len(active), row['eligible'])
            self.assertEqual(len(owned), row['depths'])
            self.assertEqual(row['right'], 8-len(shared ^ active))
            self.assertLessEqual(row['wrong_use'], row['total_use'])
            self.assertLessEqual(row['total_use'], 7*128)
            self.assertLessEqual(row['paid'], 1280)
            self.assertEqual(len(row['old']), 10)
        self.assertEqual(rows['never']['total_use'], 0)
        self.assertEqual(rows['never']['right'], 4)


if __name__ == '__main__':
    unittest.main()
