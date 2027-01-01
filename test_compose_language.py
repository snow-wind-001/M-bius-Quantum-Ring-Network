"""Offline E7 corpus and scale tests. No model calls, labels or retrieval."""
import json
import unittest

import numpy as np

from experiments import compose_language as lang
from mqr.studies.compose_language import FAMILIES, cross_bodies


class ComposeLanguageTests(unittest.TestCase):
    def test_schedule_and_separation(self) -> None:
        text, new = lang.corpus()
        self.assertEqual(FAMILIES, ('T0', 'T1', 'T2', 'H0', 'H1', 'H2', 'G0', 'G1'))
        self.assertEqual(int(new.sum()), 88)
        for i, name in enumerate(FAMILIES[:6]):
            self.assertEqual(text[i, :12].tolist(), lang.previous_questions(name))
        self.assertTrue(new[6:].all())
        self.assertEqual(len(set(text.ravel())), 160)
        for q in text.ravel():
            self.assertTrue(q.startswith(lang.PREFIX) and q.endswith(lang.SUFFIX))
            self.assertFalse(any(tag in q for tag in FAMILIES))

    def test_operand_order_and_coordinate_semantics(self) -> None:
        for name in FAMILIES:
            for j, q in enumerate(cross_bodies(name)):
                height = 'rows 6 to 10' if name == 'H2' else (
                    'top' if name in ('T2', 'H1', 'G1') else 'upper')
                side = 'columns F G H J K' if name == 'H2' else 'right'
                black, white = (height, side) if j % 2 == 0 else (side, height)
                if name == 'H0':
                    self.assertIn(f'{black} half for Black', q)
                    self.assertIn(f'{white} half for White', q)
                elif name in ('G0', 'G1'):
                    self.assertLess(q.index('White'), q.index(white))
                    self.assertLess(q.index(white), q.index('Black'))
                    self.assertLess(q.index('Black'), q.index(black))
                else:
                    self.assertLess(q.index('Black'), q.index(black))
                    self.assertLess(q.index(black), q.index('White'))
                    self.assertLess(q.index('White'), q.index(white))
        for i, term in enumerate(('tied', 'lead', 'two points', 'positive')):
            for question in cross_bodies('G0')[2*i:2*i+2]:
                self.assertIn(term, question)

    def test_assemble_without_model(self) -> None:
        text, new = lang.corpus()
        rng = np.random.default_rng(8964)
        h = rng.normal(size=(8, 20, 7)).astype(np.float32)
        v = rng.normal(size=7)
        cue = rng.normal(size=(8, 20, 3))
        cue /= np.linalg.norm(cue, axis=-1, keepdims=True)
        eps = np.asarray(1e-6)
        scale = 3*np.sqrt((h.astype(float)**2).mean(-1)+eps)
        old = {k: x[:6, :12] for k, x in dict(text=text, question=h, cue=cue, scale=scale,
                                                base=h @ v / scale).items()}
        old.update(v=v, eps=eps, token_ids=np.array([1, 2]))
        out = lang.assemble(old, dict(question=h[new], cue=cue[new]), text, new)
        np.testing.assert_array_equal(out['question'], h)
        np.testing.assert_array_equal(out['cue'], cue)
        np.testing.assert_allclose(out['base']*.5*out['scale']*2, h @ v, atol=1e-12, rtol=0)

    def test_local_signatures_and_rows(self) -> None:
        if not lang.CACHE.exists() or not lang.ORIGINAL.exists():
            self.skipTest('Optional local feature caches unavailable')
        manifest = json.loads(lang.REPORT.read_text())
        self.assertEqual(lang.sha256(lang.ORIGINAL), manifest['source_sha256'])
        self.assertEqual(lang.sha256(lang.CACHE), manifest['cache_sha256'])
        with np.load(lang.CACHE, allow_pickle=False) as out, np.load(lang.ORIGINAL) as old:
            self.assertEqual(out['question'].shape, (8, 20, 1024))
            self.assertEqual(out['cue'].shape, (8, 20, 512))
            np.testing.assert_array_equal(out['text'], lang.corpus()[0])
            for k in ('question', 'text', 'cue', 'base', 'scale'):
                np.testing.assert_array_equal(out[k][:6, :12], old[k])
            for k in ('eps', 'v', 'token_ids'):
                np.testing.assert_array_equal(out[k], old[k])


if __name__ == '__main__':
    unittest.main()
