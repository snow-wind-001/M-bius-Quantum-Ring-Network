"""E46 blind panel safeguards, using only generated positions and mocks."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import numpy as np

from analysis import strait46_panel as exam
from analysis import strait46_panel_audit as audit
from analysis.strait41_audit import canonical
from experiments import strait46_panel as panel
from mqr.go import GoBoard


class SealedPanelTest(unittest.TestCase):
    def test_ids_and_depths(self) -> None:
        self.assertEqual(panel.INDICES, range(12480, 12600))
        self.assertEqual([sum(i%8 == j for i in panel.INDICES) for j in range(8)], [15]*8)
        self.assertGreater(min(panel.INDICES), 12079)

    def test_header_payload_and_fingerprint(self) -> None:
        rows = [{'row': i} for i in range(360)]
        blob = dict(part=panel.NAME, base=12480, inputs={}, panels=rows, payload=panel.digest(rows))
        with patch.object(panel, 'sources', return_value={}), patch.object(panel, 'OUT') as out:
            def get() -> list:
                out.read_bytes.return_value = json.dumps(blob).encode()
                return panel.load()

            self.assertEqual(get(), rows)
            for item in [dict(base=12481), dict(part='online'), dict(inputs={'changed': 1}),
                         dict(panels=rows[::-1]), dict(payload='wrong'),
                         dict(panels=rows[:-1], payload=panel.digest(rows[:-1]))]:
                with patch.dict(blob, item), self.assertRaises(ValueError):
                    get()

    def test_rotation_and_mirror_cross_disjoint_parts(self) -> None:
        first = [5, 19, 32, 75, 61, 28, 40, 84]
        prior = GoBoard(10)
        for move in first:
            prior.play(move)
        old = {str(i): ({i}, set()) for i in range(14)}
        old['e44_exam'] = ({canonical(prior)}, set())
        for transform in (lambda r, c: 10*c + 9-r, lambda r, c: 10*r + 9-c):
            other = GoBoard(10)
            for move in first:
                other.play(transform(*divmod(move, 10)))
            self.assertNotEqual(prior.board, other.board)
            with patch.object(audit, 'previous_splits', return_value=dict(old)), \
                    patch.object(audit.prior, 'verify_panel',
                                 return_value=((set(), {canonical(other)}), {})), \
                    self.assertRaisesRegex(ValueError, 'overlapping'):
                audit.audit()

    def test_missing_or_substituted_pair(self) -> None:
        old = {str(i): ({i}, set()) for i in range(15)}
        current = dict(old)
        current[panel.NAME] = (set(range(120, 240)), set(range(1000, 2050)))
        record = dict(data={'file_sha256': 't'}, prior='t', **audit.prior.overlaps(current))
        with patch.object(audit.previous, 'verify'), patch.object(audit.previous, 'OUT') as prev, \
                patch.object(audit, 'digest', return_value='t'), patch.object(audit, 'OUT') as out:
            prev.read_bytes.return_value = json.dumps(audit.prior.overlaps(old)).encode()
            def get() -> dict:
                out.read_bytes.return_value = json.dumps(record).encode()
                return audit.check_inputs()

            self.assertEqual(get(), record['data'])
            pairs = dict(record['intersections'])
            pairs['1/missing'] = pairs.pop('0/1')
            for key, value in [('intersections', pairs), ('prior', 'x'), ('disjoint_pairs', 119),
                               ('data', {'file_sha256': 'x'}), ('splits', {})]:
                with patch.dict(record, {key: value}), self.assertRaises(ValueError):
                    get()

    def test_equalities_ignore_sign_and_break_by_physical_point(self) -> None:
        points = np.array([[5, 1, 7, 0, 9, 13, 11, 8, 4, 2, 3, 10, 12, 14, 6, 15]])
        maps = np.zeros((1, 3, 100), np.int64)
        maps[0, 0, 1] = 1
        answers, tie = exam.answer_key(maps, points)
        np.testing.assert_array_equal(tie, answers[1] == answers[-1])
        # L/R pair indices zero and one compare point 5 with 1 and 7.
        self.assertFalse(tie[0, 0, 0])
        self.assertTrue(answers[1][0, 0, 0])
        self.assertFalse(answers[-1][0, 0, 0])
        self.assertTrue(tie[0, 0, 1])
        self.assertFalse(answers[-1][0, 0, 1])
        self.assertTrue(tie[0, 0, 2])
        self.assertTrue(answers[-1][0, 0, 2])
        with self.assertRaises(ValueError):
            exam.answer_key(maps.astype(float), points)

    def test_direct_filter_matches_live_signed_answers(self) -> None:
        rng = np.random.default_rng(46126)
        points = np.stack([rng.choice(100, 16, replace=False) for _ in range(3)])
        raw = rng.integers(-1000000, 1000001, (3, 3, 100))
        rows = [dict(ownership=m.tolist(), points=v.tolist()) for m, v in zip(raw, points)]
        maps = raw / 1000000.
        x = exam.score.fields(maps, points)
        summary, answers, selected = exam.verify(rows, maps, x)
        self.assertEqual(answers[-1].shape, (9, 3, 120))
        self.assertEqual(summary['by_sign']['-1']['correct'], [360]*9)
        np.testing.assert_array_equal(selected, points)
        for altered in (x[::-1], x.copy() + 1.e-6, x[:6], x*np.nan):
            with self.assertRaises(ValueError):
                exam.verify(rows, maps, altered)

    def test_model_sees_only_history_and_points(self) -> None:
        row = dict(history=[9, 3], points=list(range(16)))
        with patch.object(exam, 'FIT') as fit, patch.object(exam.scale, 'inputs', return_value={}), \
                patch.object(exam.live, 'Grid') as grid:
            fit.read_bytes.return_value = b'{"inputs": {}}'
            model = grid.return_value
            model.networks = [1, 2]
            model.ids.numel.return_value = 800
            model.menu.return_value = np.zeros((16, 9))
            model.field.return_value = np.zeros((3, 100))
            maps, x, _ = exam.collect([row])
            self.assertEqual(x.shape, (9, 1, 16))
            self.assertEqual(maps.shape, (1, 3, 100))
            model.menu.assert_called_once_with(row['history'], 0, -1, row['points'])
            model.field.assert_called_once_with(row['history'], direct=True)
            model.ids.numel.return_value = 100
            with self.assertRaisesRegex(ValueError, 'eight-view'):
                exam.collect([row])

    def test_stale_archive_rejected_before_load(self) -> None:
        with patch.object(audit, 'check_inputs'), patch.object(exam, 'OUT') as report, \
                patch.object(exam, 'sources', return_value={}), patch.object(exam, 'digest', return_value='x'):
            report.read_bytes.return_value = b'{"sources":{},"arrays":"changed"}'
            with self.assertRaisesRegex(ValueError, 'changed E46 scores'):
                exam.cases()


if __name__ == '__main__':
    unittest.main()
