"""Offline integrity checks for E42 data, using no external teacher or weights."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from analysis import crossing42_panel_audit as audit
from experiments import crossing42_panel as panel


class PanelTest(unittest.TestCase):
    def test_reordered_or_modified_payload_fails(self):
        rows = [{'test': i} for i in range(360)]
        blob = dict(part='exam', base=4320, inputs={}, panels=rows, payload=panel.digest(rows))
        with patch.object(panel, 'sources', return_value={}), patch.object(panel, 'PATHS') as paths:
            def read():
                paths['exam'].read_bytes.return_value = json.dumps(blob).encode()
                return panel.load('exam')
            self.assertEqual(read(), rows)
            rows[2]['test'] = 3
            with self.assertRaises(ValueError):
                read()
            rows[2]['test'] = 2
            rows.reverse()
            with self.assertRaises(ValueError):
                read()
            rows.reverse()
            blob['part'] = 'online'
            with self.assertRaises(ValueError):
                read()

    def test_distinct_positions_and_shared_label(self):
        rows = [dict(ownership=[[0]*100 for _ in range(3)]) for _ in range(3)]
        positions = set(range(7))
        with patch.object(audit, 'replay', return_value=({0}, positions, [])):
            self.assertEqual(audit.validate(rows, range(4320, 4321)), ({0}, positions))
            rows[1]['ownership'][2][0] = 1
            with self.assertRaisesRegex(ValueError, 'repeated'):
                audit.validate(rows, range(4320, 4321))
            rows[1]['ownership'][2][0] = 0
            positions.remove(6)
            with self.assertRaisesRegex(ValueError, 'duplicates'):
                audit.validate(rows, range(4320, 4321))


if __name__ == '__main__':
    unittest.main()
