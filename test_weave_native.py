"""Offline audit of E9 native output conventions and denominators."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from experiments import weave_native as native


def synthetic() -> dict:
    rng = np.random.default_rng(105)
    scores = rng.normal(size=native.PER_STUDENT)
    return dict(seed=np.asarray(9101), nick=rng.permutation(32),
                registered=np.arange(32) % 2 == 0,
                truth=np.tile([-1, 1], (32, 64)), scores=scores, actions=np.where(scores >= 0, 1, -1))


class WeaveNativeTests(unittest.TestCase):
    def test_stored_digest_is_checked_before_replay(self) -> None:
        with TemporaryDirectory() as name:
            folder = Path(name)
            source, trace = folder/'weave_scores_9101.npz', folder/'weave_main_9101.json'
            student = synthetic()
            np.savez(source, **student)
            lessons = [dict(decision=dict(action='add' if registered else 'freeze'),
                            end=[np.packbits(a > 0).tobytes().hex() for a in row])
                       for registered, row in zip(student['registered'], student['actions'])]
            trace.write_text(json.dumps(dict(score_hash=native.sha256(source),
                results=[dict(mode='active', lessons=lessons)], names=student['nick'].tolist(),
                tables=student['truth'].tolist(), final=list(range(128)))))
            arrays, _ = native.read_student(9101, folder)
            np.testing.assert_array_equal(student['actions'], arrays['actions'])
            source.write_bytes(source.read_bytes()+b'tampered')
            with self.assertRaisesRegex(ValueError, 'hash'):
                native.read_student(9101, folder)

    def test_invalid_inputs_do_not_silently_change_the_sign(self) -> None:
        for field in ('scores', 'nick', 'truth', 'actions', 'registered'):
            record = synthetic()
            record[field] = np.zeros_like(record[field], dtype=int)
            with self.assertRaises(ValueError, msg=field):
                native.validate(9101, record)
        record = synthetic()
        record['actions'] *= -1
        with self.assertRaises(ValueError):
            native.validate(9101, record)

    def test_name_permutation_and_injection(self) -> None:
        nick = synthetic()['nick']
        idx = native.question_ids(nick[None])[0]
        for f in range(3):
            for t in (0, 127):
                np.testing.assert_array_equal(idx[:, f, t], 32*f+nick)
        rng = torch.Generator().manual_seed(3819)
        h = torch.randn(96, 16, dtype=torch.float64, generator=rng)
        v = torch.randn(16, dtype=torch.float64, generator=rng)
        scale = 6*torch.sqrt(h.square().mean(1)+1e-6)
        bias = h @ v/scale
        keys = torch.as_tensor(idx[4, 1, :3].copy())
        score = torch.tensor([-.1, .8, 0.], dtype=torch.float64)
        y = native.residuals(h, v, bias, scale, keys, score)
        torch.testing.assert_close(y @ v/scale[keys], score, rtol=0, atol=1e-13)
        torch.testing.assert_close(native.residuals(h, v, bias, scale, keys, bias[keys]), h[keys])

    def test_weighted_denominators_and_empty_groups(self) -> None:
        registered = np.zeros((2, 32), dtype=bool)
        registered[0, 0] = registered[1, :3] = True
        good = np.zeros((2, 32, 3), dtype=int)
        good[1] = 128
        summary = native.summarize(registered, dict(forced=good, exact=good, top_ab=good,
                                                    mass=good, mismatch=good*0))
        band = summary['1-8']
        self.assertEqual(band['all']['rows_per_family'], 2048)
        self.assertEqual(band['all']['families']['T']['forced'][0], .5)
        self.assertEqual(band['registered']['lessons'], 4)
        self.assertEqual(band['registered']['families']['P']['exact'][0], .75)
        self.assertIsNone(summary['17-24']['registered']['families']['H']['mass'])

    def test_h_retrieval_uses_registered_support_only(self) -> None:
        cue = np.vstack((np.eye(32), np.eye(32), np.eye(32)))
        order = synthetic()['nick'][None]
        known = np.ones_like(order, dtype=bool)
        known[:, 1] = False
        actual = native.routes(cue, order, known)[0]
        expected = np.arange(32)
        expected[1] = 0
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(native.routes(cue, order, ~np.ones_like(known)), -1)

    def test_optional_score_archive(self) -> None:
        if not native.OUT.exists():
            self.skipTest('Optional E9 native audit record unavailable')
        r = json.loads(native.OUT.read_text())
        self.assertEqual(r['seeds'], list(native.SEEDS))
        self.assertEqual(r['audit']['rows'], 393216)
        totals = {k:np.asarray(a) for k, a in r['totals'].items()}
        mask = np.asarray(r['registered'])
        self.assertEqual(native.summarize(mask, totals), r['summary'])
        self.assertTrue((totals['exact'] <= totals['forced']).all())
        self.assertTrue((totals['exact'] <= totals['top_ab']).all())
        self.assertEqual(totals['mismatch'].sum(), r['audit']['output_disagreements'])


if __name__ == '__main__':
    unittest.main()
