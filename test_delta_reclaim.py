"""Ring-off admission, rejection and reconstruction on synthetic votes."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.delta_reclaim import Compact


def student():
    rng = np.random.default_rng(20951)
    library = {str(i): {'estimated': rng.permutation(8)} for i in range(5)}
    p = Compact(library)
    for i in range(2):
        word = 'word'+str(i)
        p.activate(word,np.eye(64)[i])
        skill = p.book[word]
        skill.wins[np.arange(8),p.paths[1,3]] += 5
        p._write(word,skill.posterior()[0],None)
        p.remember(word)
    return p


class TestRelease(unittest.TestCase):
    def test_no_release_after_failure(self):
        p = student()
        original = p.book
        with patch('experiments.delta_reclaim.graduate',side_effect=ArithmeticError('mismatch')):
            with self.assertRaises(ArithmeticError):
                p.release()
        self.assertIs(p.book,original)
        self.assertGreater(len(p.book['word1'].maps),0)
        self.assertIsNone(p.serving)
        self.assertEqual(p.audit,[])

    def test_recover_and_continue(self):
        p = student()
        before = p.book['word1'].maps.copy()
        old = p.read('word1')
        p.release()
        self.assertEqual(p.audit[-1]['checked'],2*8*256*4)
        self.assertEqual(p.book['word1'].maps.size,0)
        np.testing.assert_array_equal(p.recover('word1').maps,before)
        p.activate('again',np.eye(64)[2])
        p.remember('again')
        np.testing.assert_array_equal(p.read('word1'),old)

    def test_invalid_reference_is_rejected(self):
        p = student()
        original = p.book
        p.indices['word1'] = p.indices['word1'][:1]
        with self.assertRaises(ArithmeticError):
            p.release()
        self.assertIs(p.book,original)
        self.assertIsNone(p.serving)


if __name__=='__main__':
    unittest.main()
