"""Offline E43 tests use synthetic rows only, no engine or neural weights."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from analysis import tide43_panel_audit as audit
from analysis.strait41_audit import canonical
from experiments import tide43_panel as panel
from mqr.go import GoBoard


class PanelTest(unittest.TestCase):
    def test_held_out_indices_and_balanced_depths(self):
        self.assertEqual(panel.STARTS, {'exam': 8400, 'online': 8640})
        self.assertEqual(set(panel.STARTS), set(audit.INDICES))
        for key, first in panel.STARTS.items():
            self.assertEqual(range(first, first+120), audit.INDICES[key])
            self.assertTrue(all(sum(i % 8 == j for i in audit.INDICES[key]) == 15
                                for j in range(8)))

    def test_payload_binding_and_wrong_panel(self):
        rows = [{'i': i} for i in range(360)]
        blob = dict(part='exam', base=8400, inputs={}, panels=rows, payload=panel.digest(rows))
        with patch.object(panel, 'sources', return_value={}), patch.object(panel, 'PATHS') as paths:
            def read():
                paths['exam'].read_bytes.return_value = json.dumps(blob).encode()
                return panel.load('exam')
            self.assertEqual(read(), rows)
            for key, wrong in [('inputs', {'changed': True}), ('base', 8640), ('part', 'online'),
                               ('panels', rows[::-1]), ('payload', 'bad')]:
                with patch.dict(blob, {key: wrong}), self.assertRaisesRegex(ValueError, 'invalid E43'):
                    read()

    def test_opening_to_labeled_collision_after_rotation(self):
        a, b = GoBoard(10), GoBoard(10)
        for p in [4, 11, 20, 22, 39, 17, 56, 77]:
            a.play(p)
            b.play(10*(p % 10) + 9-p//10)
        self.assertNotEqual(a.board, b.board)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            audit.overlaps({'e42_scale': ({canonical(a)}, set()), 'online': (set(), {canonical(b)})})
        b.play(0)
        result = audit.overlaps({'e42_scale': ({canonical(a)}, set()), 'online': (set(), {canonical(b)})})
        self.assertEqual(result['intersections'], {'e42_scale/online': 0})

    def test_tied_responses_are_not_counted_as_reversals(self):
        row = dict(ownership=[list(range(100)) for _ in range(3)], points=list(range(16)))
        counts = audit.equalities([row])
        self.assertEqual(counts[0], 0)
        self.assertEqual(counts[3:], [120]*6)

    def test_reject_mismatch_with_old_audit(self):
        with patch.object(audit.scale, 'Audit') as mock, patch.object(audit.scale, 'OUT') as out, \
                patch.object(audit.scale.data, 'lock', return_value={}):
            mock.return_value.finish.return_value = dict(witnesses=[], pattern='new')
            out.read_bytes.return_value = b'{"witnesses": [], "pattern": "old"}'
            with self.assertRaisesRegex(ValueError, 'does not reproduce'):
                audit.extra({})
            self.assertEqual(mock.return_value.append.call_count, 81)


if __name__ == '__main__':
    unittest.main()
