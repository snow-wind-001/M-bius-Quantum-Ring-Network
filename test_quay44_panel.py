"""E44 holdout and scoring checks. Synthetic input only, without engine or weights."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from analysis import quay44_panel_audit as audit, quay44_score as score
from analysis.strait41_audit import canonical
from experiments import quay44_panel as panel
from mqr.go import GoBoard


class PanelTest(unittest.TestCase):
    def test_new_ids_and_balanced_depths(self):
        self.assertEqual(panel.STARTS, {'exam': 9000, 'online': 9240})
        self.assertEqual(set(panel.STARTS), set(audit.INDICES))
        for key, first in panel.STARTS.items():
            self.assertEqual(range(first, first+120), audit.INDICES[key])
            self.assertTrue(all(sum(i % 8 == j for i in audit.INDICES[key]) == 15
                                for j in range(8)))
            for other in audit.prior.INDICES.values():
                self.assertTrue(set(audit.INDICES[key]).isdisjoint(other))

    def test_payload_binding_and_wrong_panel(self):
        rows = [{'i': i} for i in range(360)]
        blob = dict(part='exam', base=9000, inputs={}, panels=rows, payload=panel.digest(rows))
        with patch.object(panel, 'sources', return_value={}), patch.object(panel, 'PATHS') as paths:
            def read():
                paths['exam'].read_bytes.return_value = json.dumps(blob).encode()
                return panel.load('exam')
            self.assertEqual(read(), rows)
            for key, wrong in [('inputs', {'changed': True}), ('base', 9240), ('part', 'online'),
                               ('panels', rows[::-1]), ('payload', 'bad')]:
                with patch.dict(blob, {key: wrong}), self.assertRaisesRegex(ValueError, 'invalid E44'):
                    read()

    def test_reject_mismatch_with_earlier_audit(self):
        old = {f'e41_{i}': ({i}, set()) for i in range(5)}
        old.update(exam=({5}, set()), online=({6}, set()))
        with patch.object(audit.prior.scale, 'references', return_value=old), \
                patch.object(audit.prior, 'extra', return_value=({7}, set())), \
                patch.object(audit.prior.scale, 'OUT') as earlier, \
                patch.object(audit.prior, 'OUT') as saved, \
                patch.object(audit, 'verify_panel', side_effect=[(({8}, set()), {}), (({9}, set()), {})]):
            earlier.read_bytes.return_value = b'{}'
            saved.read_bytes.return_value = b'{"data":{}}'
            with self.assertRaisesRegex(ValueError, 'does not reproduce'):
                audit.previous()

    def test_rotation_crosses_old_and_new_panels(self):
        a, b = GoBoard(10), GoBoard(10)
        for p in [4, 11, 20, 22, 39, 17, 56, 77]:
            a.play(p)
            b.play(10*(p % 10) + 9-p//10)
        self.assertNotEqual(a.board, b.board)
        old = {f'old_{i}': ({i}, set()) for i in range(9)}
        old['e43_exam'] = ({canonical(a)}, set())
        with patch.object(audit, 'previous', return_value=old), \
                patch.object(audit, 'verify_panel',
                             side_effect=[(({42}, set()), {}), ((set(), {canonical(b)}), {})]), \
                self.assertRaisesRegex(ValueError, 'overlapping'):
            audit.audit()

    def test_reject_unverified_files_before_neural_inference(self):
        complete = {f'p{i}': 0 for i in range(66)}
        obj = dict(disjoint_pairs=66, intersections=complete, prior='known',
                   data={k: dict(file_sha256='known') for k in panel.STARTS})
        with patch.object(score, 'digest', return_value='known'), patch.object(audit, 'OUT') as saved:
            def check():
                saved.read_bytes.return_value = json.dumps(obj).encode()
                return score.check_inputs()
            self.assertEqual(check(), dict(exam='known', online='known'))
            for key, change in [('disjoint_pairs', 65), ('intersections', {**complete, 'p4': 1}),
                                ('prior', 'old'), ('data', {})]:
                with patch.dict(obj, {key: change}), self.assertRaises(ValueError):
                    check()


if __name__ == '__main__':
    unittest.main()
