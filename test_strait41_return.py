"""Constructive endpoint, protected recall and online switch tests."""
import unittest

import numpy as np

from mqr.studies.strait41_return import ARMS, Reader, safe_mix


class ReadoutGuardTests(unittest.TestCase):
    def test_maximal_safe_share(self) -> None:
        rng = np.random.default_rng(412)
        for _ in range(500):
            saved,other = rng.dirichlet([1,1,1],size=2)
            a = rng.normal(size=3)
            a *= np.sign(a@saved)
            start = a@saved
            mix,t = safe_mix(np.r_[saved,a,.5*start],other)
            self.assertGreaterEqual(mix@a,.75*start-1.e-12)
            self.assertTrue(0.<=t<=.5)
            self.assertAlmostEqual(mix.sum(),1.)
            if t<.5:
                self.assertLess((mix+1.e-6*(other-saved))@a,.75*start)
        w,t = safe_mix(np.r_[saved,np.zeros(4)],other)
        self.assertEqual(t,.5)

    def test_conflicting_alias(self) -> None:
        s = {arm:Reader(arm) for arm in ARMS}
        a = np.array([1.,-1.,0.])
        for model in s.values():
            model.begin('A')
            model.update(a,1)
            model.seal()
            model.begin('A')
            for _ in range(5):
                model.update(a,0)
            model.seal()
            self.assertGreaterEqual(model.min_ratio,.75-1.e-10)
        self.assertLess(s['open'].shared['A']@a,0.)
        self.assertGreater(s['hard'].shared['A']@a,0.)
        self.assertGreater(s['open'].clips,0)
        self.assertGreater(s['open'].recall(0)@a,0.)
        self.assertLess(s['open'].recall(1)@a,0.)

    def test_storage_and_no_side_channel(self) -> None:
        rng = np.random.default_rng(4141)
        for arm in ARMS:
            ring,fifo = Reader(arm),Reader(arm,True)
            for i in range(15):
                x = rng.normal(size=(16,3))
                reply = int(rng.integers(2))
                for model in (ring,fifo):
                    model.begin(str(i%3))
                    model.update(x[1]-x[0],reply)
                    model.seal()
                for j in range(i+1):
                    np.testing.assert_allclose(ring.recall(j),fifo.recall(j),rtol=0.,atol=1.e-9)
            self.assertEqual(len(ring.blocks),3)

    def test_prior_reads_same_alias_only(self) -> None:
        s = Reader('bank')
        for key,z in [('a',[1.,2.,3.]),('b',[9.,-9.,5.]),('a',[-3.,-1.,1.])]:
            s.begin(key)
            s.update(np.asarray(z),1)
            s.seal()
        old = s.shared['a'].copy()
        mean = np.mean([s.read(i)[:3] for i in (0,2)],0)
        s.begin('a')
        np.testing.assert_allclose(s.p,.55*old+.20*mean+.25/3.,rtol=0.,atol=1.e-12)


if __name__=='__main__':
    unittest.main()
