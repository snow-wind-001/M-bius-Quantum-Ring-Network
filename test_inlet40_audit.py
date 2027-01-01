"""Synthetic, offline checks of E40 stopping receipts and paired policy arithmetic."""
from __future__ import annotations

from copy import deepcopy
import json
import random
import unittest

import numpy as np

from analysis import inlet40_audit as audit
from mqr.go import GoBoard


def example() -> dict:
    board = GoBoard(10)
    rng = random.Random(330000000 + (17000000 + 40101) * 100)
    events = []
    for t in range(49):
        if t in audit.TIMES:
            k = audit.TIMES.index(t)
            points = audit.menu(board, random.Random(655000000 + 40101000 + k), 16)
            move = points[1]
            events.append(dict(points=points, ij=[0, 1], act=1, buy=True, gain=audit.PRICE,
                               bit=0, change=[1., .2, 0], ns=[10, 16, 18]))
        else:
            move = audit.menu(board, rng, 1)[0]
        board.play(move)
    board.play(100)
    board.play(100)
    return dict(review=False, style=1, history=board.move_history, events=events)


def arm(paid: int) -> dict:
    hits = np.full((2, 9, 17, 2), 288, dtype='u2')
    hits[:, :, :2] = 240
    hits[:, :, 2] = [286, 290]
    hits[:, :, 3] = 287
    hits[:, :, paid:] = hits[:, :, paid:paid+1]
    old = np.zeros((2, 9, 9, 2), dtype='u2')
    for i in range(9):
        old[:, i:, i] = hits[:, i, -1, None]
    return dict(hits=hits, paid=np.full((2, 9), paid), old=old)


class AuditTests(unittest.TestCase):
    def test_moves_and_unavailable_answers(self):
        original = example()
        audit.game(40101, 0, original, 1, False)
        for field, value in [('act', 0), ('buy', False), ('bit', None), ('ns', [1, 1, 0]),
                             ('change', None), ('points', list(range(16)))]:
            log = deepcopy(original)
            log['events'][3][field] = value
            with self.assertRaises(ValueError, msg=field):
                audit.game(40101, 0, log, 1, False)
        original['history'].pop()
        with self.assertRaises(ValueError):
            audit.game(40101, 0, original, 1, False)

    def test_prefix_includes_blocked_action_but_not_future(self):
        baseline = example()
        limited = deepcopy(baseline)
        limited['events'][3].update(buy=False, bit=None, ns=[8, 0, 0], change=None)
        limited['events'][4]['act'] = 0
        audit.prefix([limited], [baseline], 3)
        limited['history'][audit.TIMES[3]] = 100
        with self.assertRaises(ValueError):
            audit.prefix([limited], [baseline], 3)

    def test_opportunity_is_not_paid_count(self):
        events = [dict(gain=1., buy=i < 4) for i in range(16)]
        events[0].update(gain=0., buy=False)
        course = dict(paid=3, stopped_at=4, would_stop_at=4, estimate=audit.THRESHOLD)
        self.assertEqual(audit.bill(events, course, 'bank'), 4)
        with self.assertRaises(ValueError):
            audit.bill(events, course, 'cap')
        events[-1]['buy'] = True
        with self.assertRaises(ValueError):
            audit.bill(events, course, 'bank')
        for e in events[4:]:
            e['buy'] = True
        self.assertEqual(audit.cutoff(events, dict(paid=15, would_stop_at=4)), (4, 3))
        with self.assertRaises(ValueError):
            audit.cutoff(events, dict(paid=15, would_stop_at=0))
        for e in events[6:]:
            e['buy'] = False
        cap = dict(paid=5, stopped_at=6, would_stop_at=None, estimate=None)
        self.assertEqual(audit.bill(events, cap, 'cap'), 6)

    def test_threshold_reversals_and_signed_forgetting(self):
        data = arm(4)
        data['old'][0, 1, 0] = (285, 289)
        scores = audit.recalculate(data, np.array([[1., 1.], [2., 0.]]))
        np.testing.assert_array_equal(scores['n80'][:, 0, 0], [2, 4])
        np.testing.assert_array_equal(scores['stable'][:, 0, 0], [4, 4])
        np.testing.assert_allclose(scores['worst'][:, 0, 0], [1/360, 3/360])
        short = audit.recalculate(arm(3), np.ones((1, 2)))
        self.assertEqual(short['n80'][0, 0, 0], 2)
        self.assertEqual(short['stable'][0, 0, 0], 17)
        self.assertEqual(short['failed'][0, 0, 0], 3)

    def test_prefix_attribution_and_correlated_intervals(self):
        data = dict(bank=arm(2), keep=arm(6), solo=arm(3), reset=arm(6), cap=arm(5))
        times = {k: np.full((2, 9), 3) for k in audit.LIVE}
        masks = audit.matched_mask(times['bank'], False)
        self.assertEqual(masks.sum(), 2)
        self.assertEqual(audit.matched_mask(times['solo'], True).sum(), 18)
        results = audit.breakdown(data, times, (1, 2))
        self.assertEqual(results['bank']['paired']['all']['all']['harmed'], 0)
        self.assertEqual(results['bank']['shadow']['all']['harmed'], 18)
        self.assertEqual(results['allocation']['shorter']['paid_delta'], -36)
        self.assertEqual(results['solo']['bills']['all'], [0, 0, 54])
        effects = audit.contrast(data, times, 99, 104)
        json.dumps([effects, results], allow_nan=False)
        full = {k: v['all'] for k, v in effects.items()}
        self.assertEqual(full['direct_bank']['cost'], [-3.] * 3)
        self.assertEqual(full['carry_bank']['cost'], [-1.] * 3)
        self.assertEqual(full['interaction']['cost'], [-1.] * 3)
        self.assertEqual(full['direct_bank']['held'], [-1.] * 3)
        self.assertEqual(full['carry_bank_minus_cap']['held'][0], 1.)
        self.assertEqual(full['carry_solo']['held'], [0.] * 3)
        self.assertNotIn('worst', full['direct_bank'])
        times['reset'][1, 0] = 4
        with self.assertRaises(AssertionError):
            audit.truncated(data, times)


if __name__ == '__main__':
    unittest.main()
