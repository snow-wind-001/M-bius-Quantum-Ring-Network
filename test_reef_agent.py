"""Independent finite-step, protected response and parity checks, no model downloads."""
import unittest

import numpy as np

from experiments import reef_compact, reef_study
from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_agent import FULL, H, candidates
from mqr.studies.reef_agent import Readout, base_scores, direction, geometry
from mqr.studies.reef_compact import Alternating, Compact, make_cue, ShortReadout, WIDTH
from mqr.studies.shore_go import State


class TestSemanticStep(unittest.TestCase):
    def test_kkt_direct(self):
        rng = np.random.default_rng(290)
        for rho in (.01,.5,5.):
            x,u,y = rng.normal(size=9),rng.normal(size=(3,9)),rng.normal(size=4)
            old = rng.normal(size=(7,9))
            old[-1] = old[0]
            m = np.eye(9)+8*u.T @ u
            c = np.linalg.inv(np.linalg.inv(m)+old.T @ old/rho)
            z = direction(old,x,u,rho)
            np.testing.assert_allclose(z,c @ x,rtol=1e-10,atol=2e-10)
            dw = np.outer(z,y)/(rho+x @ z)
            update = np.vstack((dw,-old @ dw/np.sqrt(rho),np.sqrt(rho)*y/(rho+x @ z)))
            metric = np.eye(17)
            metric[:9,:9] = m
            d = np.hstack((np.vstack((old,x)),np.eye(8)*np.sqrt(rho)))
            goal = np.vstack([np.zeros((7,4)),y])
            direct = metric @ d.T @ np.linalg.solve(d @ metric @ d.T,goal)
            np.testing.assert_allclose(direct,update,atol=2.e-10)
            np.testing.assert_allclose(d @ update,goal,atol=2.e-10)

    def test_semantic_geometry_changes_update(self):
        rng = np.random.default_rng(291)
        keys = rng.normal(size=(9,15))
        labels = np.arange(9)%3
        x = rng.normal(size=15)
        u = geometry(keys,labels,'metric')
        a = direction(keys,x,u,.5)
        b = direction(keys,x,geometry(keys,labels,'plain'),.5)
        self.assertGreater(np.linalg.norm(a-b),1.e-6)
        self.assertGreaterEqual(np.linalg.eigvalsh(np.eye(15)+8*u.T @ u).min(),1-1.e-12)

    def test_shared_and_private(self):
        rng = np.random.default_rng(292)
        for m,n in [(Readout('metric'),1024),(ShortReadout('metric'),WIDTH)]:
            for i in range(30):
                v = rng.normal(size=n)
                x = v/np.linalg.norm(v)
                m.prior = base_scores(rng.dirichlet(np.ones(4)))
                old = m.shared.copy()
                delta = m.prepare(x,i%4)
                np.testing.assert_array_equal(old,m.shared)
                m.commit(delta)
                actual = m.keys @ m.shared+m.base+np.sqrt(.5)*m.private
                np.testing.assert_allclose(actual,np.eye(4)[m.labels],atol=1.e-12)

    def test_reject_invalid_step(self):
        m = ShortReadout('metric')
        m.prior = np.zeros(4)
        x = np.ones(WIDTH)/np.sqrt(WIDTH)
        update = m.prepare(x,1)
        update[-1][0,0] = 20
        with self.assertRaises(ArithmeticError):
            m.commit(update)
        self.assertFalse(m.labels.size)
        self.assertFalse(m.shared.any())

    def test_selective_histories(self):
        rng = np.random.default_rng(293)
        for i,depth in enumerate((1,2,16,32)):
            q = State(32,True)
            b = Alternating()
            b.resize(depth)
            self.assertEqual(b.width,1+depth//2)
            for j in range(140):
                p = int(rng.integers(100))
                b.observe(p)
                q.filled = min(q.filled,31)
                q.observe(p)
                if j<31 or j%2==0:
                    with self.assertRaises(ValueError):
                        _ = b.banks
                else:
                    a,c = map(int,rng.choice(100,2,replace=False))
                    mask = sum(H[:i+1])
                    self.assertEqual(candidates(b,(a,c),mask),candidates(q,(a,c),mask))

    def test_no_unpaid_evidence(self):
        s = Compact()
        cue = make_cue([.025]*10,[.1,.1,.1,.7])
        s.begin('A','B',cue)
        s.open()
        for j in range(32):
            s.push(j)
        s.offer((42,55))
        with self.assertRaises(ValueError):
            s.finish()
        s.settle(None)
        self.assertEqual(s.mask,FULL)
        s.finish()
        self.assertEqual(s.count['paid'],0)
        self.assertFalse(s.words or s.maps or s.index)

    def test_schedule_isolation(self):
        for module in [reef_study,reef_compact]:
            rows = module.schedule(module.SEEDS[0])[0]
            self.assertEqual(len({r.text for r in rows}),81)
            self.assertFalse({r.text for r in rows} & {r.held for r in rows})
            self.assertEqual(sum(r.repeat>=0 for r in rows),10)
            for r in rows:
                if r.repeat>=0:
                    self.assertEqual(r.code,rows[r.repeat].code)

    def test_invalid_cue(self):
        s = Compact()
        with self.assertRaises(ValueError):
            s.begin('A','B',Cue(np.ones(3),np.ones(4)/4))
        with self.assertRaises(ValueError):
            make_cue([0]*10,[1,2,3,4])


if __name__=='__main__':
    unittest.main()
