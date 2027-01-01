"""Synthetic checks for E42 shard integrity and exposure to other splits."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from analysis.crossing42_scale_audit import Audit
from experiments import crossing42_data as data


class ScaleTest(unittest.TestCase):
    def test_resume_without_teacher_and_reject_drift(self):
        rows = [{'seq': i} for i in range(120)]
        keys = {'source': 'local'}
        blob = dict(start=5000, keys=keys, items=rows, payload=data.digest(rows))
        with TemporaryDirectory() as directory, patch.object(data, 'PATH', Path(directory)), \
                patch.object(data.env, 'SayuriGTPClient') as engine:
            file = data.PATH / '5000.json'
            data.publish(file, blob)
            self.assertEqual(data.fetch((5000, keys)), 5000)
            self.assertEqual(data.read(5000, keys), rows)
            with self.assertRaises(FileExistsError):
                data.publish(file, {})
            self.assertEqual(list(data.PATH.iterdir()), [file])
            with self.assertRaises(ValueError):
                data.fetch((5000, {}))
            rows[-1]['seq'] = 1
            file.write_text(json.dumps(blob))
            with self.assertRaises(ValueError):
                data.fetch((5000, keys))
            engine.assert_not_called()

    def test_openings_crossing_labeled_states_and_repeated_histories_are_flagged(self):
        run = Audit({'old': ({0}, {1})})
        run.register(5000, {2}, set(range(2, 9)))
        self.assertEqual(run.witnesses, [])
        run.register(5001, {1}, set(range(8, 17)))
        self.assertEqual(run.witnesses, [dict(opening=5001, split='old', overlap=1),
                                         dict(opening=5001, split='scale', previous=5000)])
        run.register(5002, {18}, set(range(19, 27)))
        self.assertEqual(run.witnesses[-1]['split'], 'within')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            run.finish()

    def test_exact_numbered_shards(self):
        indices = [n for start in data.STARTS for n in range(start, start+40)]
        self.assertEqual(indices, list(range(5000, 8240)))


if __name__ == '__main__':
    unittest.main()
