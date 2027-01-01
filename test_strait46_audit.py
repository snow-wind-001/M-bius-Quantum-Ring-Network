"""Synthetic checks for E46's independent source and action auditor."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import unittest

import numpy as np

from analysis import strait46_audit as audit


def alternative(mode: str) -> tuple:
    earlier = [np.array([.92, .05, .03]), np.array([.20, .64, .16]), np.array([.11, .01, .88])]
    return audit.sources(mode, earlier, np.array([.33, .56, .11]), np.array([1., 2., 3.]))


class PosteriorChecks(unittest.TestCase):
    def test_priors_and_scrambled_address(self) -> None:
        t, s, w = alternative('switch')
        np.testing.assert_allclose(t[0], .95*np.array([.11, .01, .88])+.05/3)
        np.testing.assert_allclose(t[1], .95*np.array([.56, .345, .095])+.05/3)
        np.testing.assert_allclose(t[2], 1./3)
        np.testing.assert_array_equal(w, [.60, .25, .15])
        np.testing.assert_allclose(alternative('shuffle')[0], np.roll(t, 1, axis=1))
        np.testing.assert_array_equal(alternative('shuffle')[1], s)
        np.testing.assert_allclose(alternative('reset')[0], 1./3)
        np.testing.assert_array_equal(alternative('fixed')[2], [1., 0., 0.])
        np.testing.assert_array_equal(alternative('reset')[2], [0., 0., 1.])

    def test_source_power_matches_direct_enumeration(self) -> None:
        rng = np.random.default_rng(46121)
        cards = list(rng.normal(size=(4, 9)))
        for mode in audit.MODES:
            t, s, prior = src = alternative(mode)
            p, mass = audit.infer(src, cards, mode in audit.POWER)
            ref = np.zeros((3, 18))
            for r in range(3):
                for i in range(18):
                    j, k = divmod(i%9, 3)
                    sg = 1 if i < 9 else -1
                    prob = np.prod([.5+.47*np.tanh(6*sg*z[i%9]) for z in cards])
                    ref[r, i] = prob*t[r, j]*s[k]/2.
                v = ref[r].sum()
                ref[r] *= prior[r]*(v if mode in audit.POWER else 1.)
            ref /= ref.sum()
            np.testing.assert_allclose(mass, ref, rtol=0., atol=1.e-14)
            np.testing.assert_allclose(p, ref.sum(0), rtol=0., atol=1.e-14)

    def test_first_reply_leaves_time_and_source_unchanged(self) -> None:
        src = alternative('switch')
        p, j = audit.infer(src, [], True)
        first = np.linspace(-.9, .9, 9)
        q, k = audit.infer(src, [first], True)
        np.testing.assert_allclose(audit.axes(p)[0], audit.axes(q)[0], rtol=0., atol=1.e-14)
        np.testing.assert_allclose(j.sum(1), k.sum(1), rtol=0., atol=1.e-14)
        self.assertGreater(np.max(np.abs(audit.signed(q))), .1)

    def test_route_cannot_be_resampled_as_independent_replies(self) -> None:
        rng = np.random.default_rng(46078)
        src = alternative('switch')
        cards = [rng.normal(size=9)]
        choices = rng.normal(size=(7, 9))
        for power in (False, True):
            _, joint = audit.infer(src, cards, power)
            for sign in (1., -1.):
                updated = audit.next_states(joint, audit.likelihood(sign*choices), power)
                for row, z in zip(updated, choices, strict=True):
                    full, _ = audit.infer(src, cards+[sign*z], power)
                    np.testing.assert_allclose(row, full, rtol=0., atol=1.e-14)
        naive = audit.next_states(joint, audit.likelihood(choices), False)
        actual = audit.next_states(joint, audit.likelihood(choices), True)
        self.assertGreater(np.max(np.abs(naive-actual)), .01)

    def test_ideal_evidence_can_escape_an_overconfident_clock(self) -> None:
        history = [np.array([1., 0., 0.])]*3
        cards = [np.full(9, .6), np.full(9, -.6)]
        cards[1][3:6] = .6
        for mode in ('fixed', 'blend', 'switch'):
            src = audit.sources(mode, history, None, np.ones(3))
            p, _ = audit.infer(src, cards, mode == 'switch')
            time = audit.axes(p)[0]
            self.assertEqual(time[1] > .5, mode != 'fixed')
            if mode == 'fixed':
                self.assertGreater(src[0][0, 0]/src[0][0, 1], audit.old.bound(2))
        a, b = 1.-.94**2, 1.+.94**2
        for power in (1, 2):
            def gap(x):
                return ((a+b)*x-a)*(a+(b-a)*x)**(power-1)
            self.assertGreater(.85*gap(1/60)+.15*gap(1/3), 0.)

    def test_two_reply_classification_bound(self) -> None:
        rng = np.random.default_rng(46082)
        for _ in range(24):
            q = np.sort(rng.dirichlet(np.ones(3)))[::-1]
            scope = rng.dirichlet(np.ones(3))
            bound = max(q[0], (q[0]+q[1])*(1.+.94**2)/2)
            first = rng.uniform(-1., 1., size=9)
            for y in (-1, 1):
                second = rng.uniform(-1., 1., size=(120, 9))
                z = (.94**2*y*np.tanh(6*first)*np.tanh(6*second)).reshape(-1, 3, 3)@scope
                rates = ((1.+z)*q/2).max(1)+((1.-z)*q/2).max(1)
                self.assertLessEqual(rates.max(), bound+1.e-14)
            best = .94**2*np.array([1., -1., 0.])
            rate = ((1.+best)*q/2).max()+((1.-best)*q/2).max()
            self.assertAlmostEqual(rate, bound, places=14)

    def test_leading_source_need_not_favor_truth(self) -> None:
        clocks = np.array([[.8, .1, .1], [.1, .1, .8], [1./3]*3])
        out = audit.source_tally(clocks, np.array([.6, .25, .15]), 2)
        self.assertEqual((out['poor_source'], out['recent_wrong_majority']), (1, 1))
        tied = audit.source_tally(clocks, np.array([.45, .45, .1]), 2)
        self.assertEqual((tied['poor_source'], tied['tied']), (0, 1))


class MenuChecks(unittest.TestCase):
    def test_reachability_partition_including_ties(self) -> None:
        post = np.zeros((2, 4, 18))
        post[:, :, 0] = 1.
        self.assertEqual(audit.outcome(post, 0, 0, 1), 'unreachable')
        post[0, 0, 3] = 1.
        self.assertEqual(audit.outcome(post, 0, 0, 1), 'unreachable')
        post[0, 0, 0] = 0.
        self.assertEqual(audit.outcome(post, 2, 0, 1), 'selection')
        self.assertEqual(audit.outcome(post, 0, 1, 1), 'reply')
        self.assertEqual(audit.outcome(post, 0, 0, 1), 'right')

    def test_aligned_prices_against_brute_force(self) -> None:
        rng = np.random.default_rng(46125)
        questions = rng.normal(size=(6, 9))
        tie = np.arange(6) % 2 == 0
        src, cards = alternative('switch'), [rng.normal(size=9)]
        p, joint = audit.infer(src, cards, True)
        got, _ = audit.aligned_prices(questions, joint, tie, True)
        candidate = audit.likelihood(questions)
        target = np.zeros(6)
        for a, q in enumerate(questions):
            for y in (0, 1):
                reply = candidate[a] if y else 1.-candidate[a]
                final, _ = audit.infer(src, cards+[(2*y-1)*q], True)
                mass = p*reply
                target[a] += .02*float(mass@np.log(reply/mass.sum()))
                for b, other in enumerate(questions):
                    if a == b:
                        continue
                    before = int(audit.picks(other@audit.signed(p), tie[b]))
                    after = int(audit.picks(other@audit.signed(final), tie[b]))
                    target[a] += (after-before)*float(mass@(2*candidate[b]-1))/5.
        np.testing.assert_allclose(got, target, rtol=0., atol=1.e-14)

    def test_billing_order_and_read_only_revisit(self) -> None:
        points = list(range(16))
        e = dict(points=points, x=np.zeros((16, 9)).tolist(), ij=[0, 1], act=0, gain=0.,
                 buy=True, bit=0, calls=1, change=[0., 1., 0])
        paid = dict(history=[0]*52, events=[deepcopy(e) for _ in range(8)])
        for ev in paid['events'][4:]:
            ev.update(buy=False, calls=0, bit=None, change=None)

        def check(game, review=None):
            tally = Counter()
            audit.moves(game, 0, True, alternative('switch'), review,
                        tally, defaultdict(Counter), Counter())
            return tally

        self.assertEqual(check(paid)['paid'], 4)
        for n, change in [(0, dict(act=1)), (0, dict(ij=[0, 2])), (0, dict(gain=.1)),
                          (1, dict(buy=False)), (4, dict(bit=1)), (6, dict(change=[0., 1., 0]))]:
            modified = deepcopy(paid)
            modified['events'][n].update(change)
            with self.assertRaises(ValueError):
                check(modified)
        review = dict(history=paid['history'],
                      events=[dict(e, buy=False, change=None) for _ in range(8)])
        self.assertEqual(check(review, np.zeros(9))['review'], 8)
        review['events'][0]['buy'] = True
        with self.assertRaisesRegex(ValueError, 'commitment'):
            check(review, np.zeros(9))

    def test_resampled_opening_reapplies_persistent_threshold(self) -> None:
        hits = np.zeros((27, 5, 120), dtype=np.uint16)
        hits[:, 1:, :] = 288
        hits[:, 2, 0] = 287
        hits[:, 2, 1] = 289
        data = [dict(hits=hits, paid=np.full(27, 4))]
        users, starts = np.ones((2, 1), int), np.ones((2, 120))
        starts[1, :2] = [2, 0]
        out = audit.population(data, users, starts)
        np.testing.assert_array_equal(out['novel'][:, 1], [3, 9])
        np.testing.assert_array_equal(out['stable'][:, 3], [6, 6])
        hits[:, 4, :] = 287
        out = audit.population(data, users, starts)
        np.testing.assert_array_equal(out['novel'][:, 1], [15, 15])
        np.testing.assert_array_equal(out['change'][:, 3], [0, 0])


if __name__ == '__main__':
    unittest.main()
