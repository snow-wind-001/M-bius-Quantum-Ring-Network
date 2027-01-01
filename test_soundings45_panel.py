"""E45 synthetic holdout checks. No dataset, engine, GPU or model required."""
from __future__ import annotations

from hashlib import sha256
import json
from unittest.mock import Mock, patch
import unittest

from analysis import soundings45_panel_audit as audit
from analysis.strait41_audit import canonical
from experiments import soundings45_panel as panel
from mqr.go import GoBoard


class PanelTest(unittest.TestCase):
    def test_new_ids_and_balanced_depths(self) -> None:
        self.assertEqual(panel.STARTS, {'exam': 9600, 'online': 9840})
        self.assertEqual(set(panel.STARTS), set(audit.INDICES))
        self.assertTrue(set(audit.INDICES['exam']).isdisjoint(audit.INDICES['online']))
        for key, first in panel.STARTS.items():
            self.assertEqual(range(first, first + 120), audit.INDICES[key])
            self.assertTrue(all(sum(i % 8 == j for i in audit.INDICES[key]) == 15
                                for j in range(8)))
            for other in audit.prior.INDICES.values():
                self.assertTrue(set(audit.INDICES[key]).isdisjoint(other))

    def test_bind_part_order_payload_and_dependencies(self) -> None:
        rows = [{'i': i} for i in range(360)]
        blob = dict(part='exam', base=9600, inputs={}, panels=rows, payload=panel.digest(rows))
        with patch.object(panel, 'sources', return_value={}), patch.object(panel, 'PATHS') as paths:
            def read() -> list:
                paths['exam'].read_bytes.return_value = json.dumps(blob).encode()
                return panel.load('exam')

            self.assertEqual(read(), rows)
            for key, wrong in [('inputs', {'changed': True}), ('base', 9840), ('part', 'online'),
                               ('panels', rows[::-1]), ('payload', 'bad')]:
                with patch.dict(blob, {key: wrong}), self.assertRaisesRegex(ValueError, 'invalid E45'):
                    read()
            short = rows[:-1]
            with patch.dict(blob, panels=short, payload=panel.digest(short)), \
                    self.assertRaisesRegex(ValueError, 'invalid E45'):
                read()

    def test_reject_file_changed_during_reconstruction(self) -> None:
        source = Mock()
        source.PATHS = {'exam': Mock()}
        source.PATHS['exam'].read_bytes.side_effect = [b'initial', b'changed']
        source.load.return_value = []
        with patch.object(audit.prior, 'validate', return_value=(set(), set())), \
                self.assertRaisesRegex(ValueError, 'changed during audit'):
            audit.verify_panel(source, 'exam', range(0))

    def test_no_partial_success_on_missing_partition(self) -> None:
        old = {f'old_{i}': ({i}, set()) for i in range(11)}
        with patch.object(audit, 'previous', return_value=old), \
                patch.object(audit, 'verify_panel', side_effect=[(({20}, set()), {}), (({21}, set()), {})]), \
                self.assertRaisesRegex(ValueError, 'incomplete partitions'):
            audit.audit()

    def test_reject_mismatch_with_earlier_audit(self) -> None:
        old = {f'old_{i}': ({i}, set()) for i in range(10)}
        with patch.object(audit.prior, 'previous', return_value=old), \
                patch.object(audit.prior.prior, 'OUT') as earlier, \
                patch.object(audit.prior, 'OUT') as saved, \
                patch.object(audit, 'verify_panel', side_effect=[(({10}, set()), {}), (({11}, set()), {})]):
            earlier.read_bytes.return_value = b'{}'
            saved.read_bytes.return_value = b'{"data":{}}'
            with self.assertRaisesRegex(ValueError, 'does not reproduce'):
                audit.previous()

    def test_rotation_crosses_old_opening_and_new_labeled_position(self) -> None:
        a, b = GoBoard(10), GoBoard(10)
        for p in [4, 11, 20, 22, 39, 17, 56, 77]:
            a.play(p)
            b.play(10 * (p % 10) + 9 - p // 10)
        self.assertNotEqual(a.board, b.board)
        old = {f'old_{i}': ({i}, set()) for i in range(11)}
        old['e44_exam'] = ({canonical(a)}, set())
        with patch.object(audit, 'previous', return_value=old), \
                patch.object(audit, 'verify_panel',
                             side_effect=[(({42}, set()), {}), ((set(), {canonical(b)}), {})]), \
                self.assertRaisesRegex(ValueError, 'overlapping'):
            audit.audit()

    def test_reflection_between_new_panels(self) -> None:
        a, b = GoBoard(10), GoBoard(10)
        for p in [4, 11, 20, 22, 39, 17, 56, 77]:
            a.play(p)
            b.play(10 * (p // 10) + 9 - p % 10)
        self.assertNotEqual(a.board, b.board)
        old = {f'old_{i}': ({i}, set()) for i in range(12)}
        with patch.object(audit, 'previous', return_value=old), \
                patch.object(audit, 'verify_panel',
                             side_effect=[(({canonical(a)}, set()), {}), (({canonical(b)}, set()), {})]), \
                self.assertRaisesRegex(ValueError, 'overlapping'):
            audit.audit()

    def test_check_inputs_rejects_substituted_zero_pairs_and_drift(self) -> None:
        old = {f'old_{i}': ({i}, set()) for i in range(10)}
        earlier = dict(old, exam=({10}, set()), online=({11}, set()))
        previous = json.dumps(audit.overlaps(earlier)).encode()
        table = dict(old, e44_exam=({10}, set()), e44_online=({11}, set()),
                     exam=({12}, set()), online=({13}, set()))
        files = {name: Mock() for name in panel.STARTS}
        for name, file in files.items():
            file.read_bytes.return_value = name.encode()
        keys = {name: sha256(name.encode()).hexdigest() for name in files}
        record = dict(**audit.overlaps(table), prior=sha256(previous).hexdigest(),
                      data={k: dict(file_sha256=v) for k, v in keys.items()})
        with patch.object(audit.prior, 'OUT') as earlier_file, patch.object(audit, 'OUT') as saved, \
                patch.object(panel, 'PATHS', files):
            earlier_file.read_bytes.return_value = previous

            def read() -> dict:
                saved.read_bytes.return_value = json.dumps(record).encode()
                return audit.check_inputs()

            self.assertEqual(read(), keys)
            self.assertEqual(record['disjoint_pairs'], 91)
            wrong = dict(record['intersections'])
            wrong['bogus/pair'] = wrong.pop('exam/online')
            overlap = {**record['intersections'], 'e44_exam/online': 1}
            for key, value in [('disjoint_pairs', 90), ('intersections', wrong),
                               ('intersections', overlap), ('prior', 'changed'), ('data', {})]:
                with patch.dict(record, {key: value}), self.assertRaises(ValueError):
                    read()
            files['online'].read_bytes.return_value = b'replaced'
            with self.assertRaisesRegex(ValueError, 'unaudited'):
                read()


if __name__ == '__main__':
    unittest.main()
