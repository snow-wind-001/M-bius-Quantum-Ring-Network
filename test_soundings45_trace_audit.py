"""Independent expected-value and credit checks using synthetic signed replies."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from analysis import soundings45_trace_audit as audit
from mqr.studies.soundings45_student import action_gain, actor


def exhaustive(delta: np.ndarray, p: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """Sum over question, hidden class, answer and all remaining future targets."""
    scores = np.column_stack((delta, -delta))
    q = .03 + .94/(1.+np.exp(-12.*scores))

    def choose(d: np.ndarray, j: int) -> int:
        gap = sum(w*u for w, u in zip(scores[j], d, strict=True))
        return int(tie[j] if abs(gap) <= 1.e-12 else gap > 0.)

    out = np.zeros(len(delta))
    for i in range(len(delta)):
        for probability in (q[i], 1.-q[i]):
            mass = probability*p
            later = .997*mass/mass.sum()+.0005
            for j in range(len(delta)):
                if i == j:
                    continue
                a, b = choose(p, j), choose(later, j)
                for k, weight in enumerate(mass):
                    for y, prob in enumerate((1.-q[j,k], q[j,k])):
                        out[i] += weight*prob*(int(b==y)-int(a==y))/(len(delta)-1)
    return out


class ForecastTest(unittest.TestCase):
    def test_independent_exhaustive_six_hypotheses(self) -> None:
        rng = np.random.default_rng(451513)
        for n in (2, 5, 12):
            for p in (np.full(6, 1./6), rng.dirichlet(np.ones(6))):
                delta = rng.normal(size=(n, 3))
                tie = rng.random(n) > .5
                table = audit.forecast(delta, p, tie)
                expected = exhaustive(delta, p, tie)
                np.testing.assert_allclose(table['action'], expected, atol=1.e-14, rtol=0.)
                np.testing.assert_allclose(action_gain(delta, p, tie), expected, atol=1.e-14, rtol=0.)
                audit.diagnostic(table)

    def test_raw_gap_can_reverse_a_positive_conditional_correlation(self) -> None:
        delta = np.array([[1., 1., 1.], [-1., .3, .3]])
        p = np.full(6, 1./6)
        tie = np.array([True, False])
        scores = audit.forecast(delta, p, tie)
        self.assertGreater(scores['potential'][0], .12)
        self.assertLess(scores['action'][0], -.12)
        self.assertAlmostEqual(scores['potential'][0], -scores['action'][0], places=14)
        self.assertAlmostEqual(scores['before'][0], 0.)
        self.assertGreater(scores['after'][0], .25)
        self.assertEqual(audit.diagnostic(scores)['changed'], 1)

    def test_question_itself_is_not_a_target(self) -> None:
        delta = np.array([[.5, .5, .5], [0., 0., 0.]])
        scores = audit.forecast(delta, np.full(6, 1./6), np.array([False, True]))
        self.assertGreater(scores['info'][0], 0.)
        np.testing.assert_allclose(scores['action'], 0., atol=1.e-15, rtol=0.)

    def test_reversing_every_pair_preserves_forecast(self) -> None:
        rng = np.random.default_rng(451514)
        delta = rng.uniform(-1., 1., (120, 3))
        p = rng.dirichlet(np.ones(6))
        tie = rng.random(120) > .5
        left = audit.forecast(delta, p, tie)
        right = audit.forecast(-delta, p, ~tie)
        for key, expected in left.items():
            np.testing.assert_allclose(right[key], expected, atol=1.e-14, rtol=0.)

    def test_invalid_probabilities_and_single_pair(self) -> None:
        bad = [np.full(6, .2), np.full(6, np.nan), np.array([-.2,.4,.2,.2,.2,.2])]
        for p in bad:
            with self.assertRaisesRegex(ValueError, 'invalid menu'):
                audit.forecast(np.zeros((2,3)), p, np.zeros(2, bool))
        with self.assertRaisesRegex(ValueError, 'invalid menu'):
            audit.forecast(np.zeros((1,3)), np.full(6, 1./6), np.zeros(1, bool))


class HistoryTest(unittest.TestCase):
    def test_e45_sign_order_and_never_seen_combinations(self) -> None:
        base = [(3*i+(i+block)%3, audit.NAMES[(i+block)%3], 1, i)
                for block in range(3) for i in range(3)]
        with patch.object(audit, 'curriculum', return_value=base):
            stream = audit.script(45101)
        self.assertEqual([s[-1] for s in stream],
                         [-1,1,1,-1,1,1,-1,1,1,-1,-1,1,-1,-1,1,1,-1,-1])
        self.assertTrue({s[0] for s in stream[:15]}.isdisjoint(s[0] for s in stream[15:]))

    def test_first_answer_and_full_protected_trajectory(self) -> None:
        ids = ['a', 'b', 'c'] * 6
        for mode in ('memory', 'fresh', 'joint', 'reset'):
            rng = np.random.default_rng(451515)
            direct = audit.Clerk('pair_'+mode, [(0, name, 0, 1, 1) for name in ids])
            ring = actor(mode)
            for i, name in enumerate(ids):
                ring.begin(name)
                direct.begin(name)
                for _ in range(8):
                    pts = rng.choice(100, 16, replace=False).tolist()
                    x = rng.uniform(-1., 1., (16,3))
                    expected = direct.choose(x, pts, i, False)
                    pair, act, buy, utility = ring.choose(x, pts)
                    self.assertEqual((pair, act, buy), expected[:3])
                    self.assertAlmostEqual(utility, expected[3], places=12)
                    if buy:
                        bit = int(rng.integers(2))
                        delta = x[pair[1]]-x[pair[0]]
                        change = ring.update(delta, bit)
                        direct.update((2*bit-1)*delta, change)
                        np.testing.assert_allclose(ring.post, direct.trace[-1].ravel(),
                                                   rtol=0., atol=1.e-12)
                row = dict(post=ring.post, start=direct.initial.ravel(), paid=len(ring.cards))
                ring.seal()
                row.update(weights=ring.recall(i), margin=ring.read(i)[9])
                if hasattr(ring, 'credit'):
                    row['credit'] = ring.credit
                direct.seal(row)
                self.assertEqual(direct.counts['checks'], ring.checked)
                self.assertEqual(direct.counts['reversed'], ring.reversed)
                for k in range(i+1):
                    np.testing.assert_allclose(direct.recall(k)[0], ring.recall(k), atol=1.e-12, rtol=0.)
            self.assertEqual(direct.counts['readouts'], 171)

    def test_review_has_no_feedback_or_write(self) -> None:
        clerk = audit.Clerk('pair_memory', [(0, 'a', 0, 1, 1)])
        clerk.begin('a')
        clerk.update(np.array([.2, -.25, .05]), None)
        clerk.update(np.array([.1, .09, .05]), None)
        p = clerk.trace[-1].ravel()
        signed = p[:3]-p[3:]
        margin = min(z@signed for z in clerk.cards if z@signed > 2.e-9)
        clerk.seal(dict(start=clerk.initial.ravel(), post=p, paid=2, weights=signed,
                        margin=margin, credit=clerk.mass))
        before = clerk.posts[0].copy()
        pair, _, paid, value, note = clerk.choose(np.zeros((16,3)), list(range(16)), 0, True)
        self.assertEqual((pair, paid, value, note), ([0,1], False, 0., None))
        np.testing.assert_array_equal(before, clerk.posts[0])

    def test_forged_update_rejected(self) -> None:
        clerk = audit.Clerk('pair_reset', [(0, 'b', 0, 1, 1)])
        clerk.begin('b')
        with self.assertRaisesRegex(ValueError, 'step mismatch'):
            clerk.update(np.array([.2, -.25, .05]), [0.,1.,0.])


if __name__ == '__main__':
    unittest.main()
