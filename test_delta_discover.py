"""Offline checks of causal cross-block retrieval and recoverable evidence."""
import unittest

import numpy as np

from mqr.studies.delta_discover import Retrieval, Transient


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20833)
        self.source = {str(i): {'estimated': rng.permutation(8)} for i in range(15)}
        self.keys = np.eye(64)

    def test_ordered_calls(self):
        p = Retrieval(self.source)
        self.assertEqual(p.archive(), [])
        for i in range(15):
            for j in range(15):
                np.testing.assert_array_equal(p.paths[i,j], p.library[j][p.library[i]])
        with self.assertRaises(ValueError):
            Retrieval({'a': {'estimated': [256]*8}})

    def test_release_and_rebuild(self):
        full, slim = Retrieval(self.source, 4), Transient(self.source, 4)
        for j in range(10):
            word = 'lesson'+str(j)
            for p in (full,slim):
                p.activate(word,self.keys[j])
                s = p.book[word]
                s.wins[np.arange(8),p.paths[j%2,2+j%2]] += j+3
                p._write(word,s.posterior()[0],None)
                p.remember(word)
            self.assertEqual(full.ranking,slim.ranking)
            np.testing.assert_array_equal(full.weights,slim.weights)
            self.assertEqual(slim.payload()['history'],0)
            self.assertEqual(slim.temporary,full.payload()['history'])
        self.assertEqual(set(slim.ranking),set(range(4)))

    def test_commit_order(self):
        for cls in (Retrieval,Transient):
            p = cls(self.source)
            for i in range(8):
                p.observe(i)
            p.offer('first',self.keys[0],0,False,(9,37))
            with self.assertRaises(ValueError):
                p.remember('first')
            p.settle(True)
            with self.assertRaises(ValueError):
                p.activate('later',self.keys[1])
            p.remember('first')
            for bad in ('first','wrong'):
                with self.assertRaises(ValueError):
                    p.remember(bad)
            with self.assertRaises(ValueError):
                p.activate('first',self.keys[0])
            self.assertEqual(p.committed,1)
            self.assertEqual(p.paid,1)


if __name__=='__main__':
    unittest.main()
