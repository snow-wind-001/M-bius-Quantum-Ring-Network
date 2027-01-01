"""E25 tests. No download or engine needed; the bundled cue tables are sufficient."""
import math
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from experiments.shoal_budget import Capped
from experiments.shoal_live import Archive
from experiments.shoal_study import matrix, schedule
from mqr.studies.lagoon_agent import DIM, EYE, choice, outputs
from mqr.studies.shoal_agent import Memory, Revisable
from mqr.studies.shoal_pilot import Pilot, marginals
from mqr.studies.shoal_query import Dialogue, expand, forecast
from mqr.studies.shoal_reserve import Reserved


class White:
    def reply(self, b):
        return b.legal_moves(include_pass=False)[0]

    def encode(self, text):
        return np.eye(1,DIM)[0].tolist()


class TestShoal(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(25701)
        x = rng.normal(size=(27,DIM))
        self.x = x/np.linalg.norm(x,axis=1,keepdims=True)

    def test_minimum_length_lift_and_edit(self):
        s = Memory()
        for j,x in enumerate(self.x):
            step = s.prepare(x,j%8)
            self.assertEqual(len(s.keys),j)
            s.commit(step)
        before = s.dual.copy()
        design = np.column_stack((self.x,math.sqrt(.5)*np.eye(len(self.x))))
        old = design.T @ before
        u = s.prepare(self.x[4],7)
        np.testing.assert_array_equal(s.dual,before)
        s.commit(u)
        new = design.T @ s.dual
        self.assertAlmostEqual(np.linalg.norm(old-new),u.step,places=12)
        delta = np.zeros((len(self.x),8))
        delta[4] = EYE[7]-EYE[4]
        np.testing.assert_allclose(design@(new-old),delta,atol=1.e-12)
        expected = np.linalg.lstsq(design,delta,rcond=None)[0]
        np.testing.assert_allclose(new-old,expected,atol=1.e-12)
        self.assertIsNone(s.prepare(self.x[4],7))

    def test_same_prefix_is_not_same_cue(self):
        x = self.x[:2].copy()
        x[1] = x[0]
        x[1,-1] *= -1
        s = Memory()
        for i,v in enumerate(x):
            s.commit(s.prepare(v,i))
        self.assertEqual(s.find(x[0]),0)
        self.assertEqual(s.find(x[1]),1)
        np.testing.assert_allclose(s.scores(x),EYE[:2],atol=1.e-12)

    def test_table_equivalence(self):
        a,b = Memory(),Memory(table=True)
        for j in list(range(17))+[4,9,14]:
            for c in (a,b):
                c.commit(c.prepare(self.x[j],(j+len(c.keys))%8))
            np.testing.assert_allclose(a.scores(self.x),b.scores(self.x),atol=1.e-12)
        self.assertLess(a.drift,1.e-12)

    def test_partial_commit_is_forbidden(self):
        a = Revisable('locked')
        a.begin(self.x[:3])
        a.q = (1,10,30)
        a._promote()
        a.begin(self.x[[0,4,5]])
        a.q = (4,10,30)
        a._promote()
        self.assertFalse(a.accepted)
        self.assertEqual([len(b.keys) for b in a.channels],[1,1,1])
        self.assertEqual(a.meter['refused'],1)

    def test_missing_evidence_and_revision(self):
        a = Reserved()
        a.begin(self.x[:3])
        a.finish()
        first = a.infer(self.x[None,:3])
        self.assertEqual(a.reserve_bytes(),3*8*DIM+3)
        for c,x in zip(a.channels,self.x[:3]):
            c.commit(c.prepare(x,7))
        self.assertFalse(np.array_equal(a.stored(self.x[None,:3]),first))
        np.testing.assert_array_equal(a.infer(self.x[None,:3]),first)
        a.begin(self.x[:3])
        a.q = (3,10,25)
        a._promote()
        self.assertEqual(a.reserve_bytes(),0)
        self.assertEqual(a.meter['released'],1)
        np.testing.assert_array_equal(a.infer(self.x[None,:3]),[[3,10,25]])

    def test_intervention_material_is_disjoint(self):
        for seed in (25102,25203,25406,25611):
            xs,panels = schedule(seed)
            self.assertEqual(len(xs),116)
            self.assertEqual(sum(c.kind=='change' for c in xs),10)
            self.assertEqual(sum(c.kind=='same' for c in xs),10)
            train_words = {t for c in xs for t in c.task.text}
            for ts in panels.values():
                self.assertFalse(train_words & {t for c in ts for t in c.text})
            for i in range(3):
                self.assertEqual(len({c.task.text[i] for c in xs if c.source<0}),96)
            for c in xs:
                if c.source>=0:
                    previous = xs[c.source].task
                    self.assertEqual(previous.text,c.task.text)
                    mismatch = sum(a!=b for a,b in zip(previous.lags,c.task.lags))
                    self.assertEqual(mismatch,int(c.kind=='change'))

    def test_expanded_menu_matches_scalar(self):
        rng = np.random.default_rng(25013)
        r = random.Random(25012)
        a = Dialogue()
        a.begin(self.x[:3])
        for p in r.sample(range(100),32):
            a.push(p)
        for _ in range(8):
            a.mass = rng.random((8,8,8))
            a.mass /= a.mass.sum()
            a.q = choice(a.mass)
            pos = r.sample(range(100),12)
            menus = list(zip(pos[::2],pos[1::2]))
            full = expand(menus)
            p = forecast(a.state,a.mass,full)
            np.testing.assert_allclose(p,[a.mass[outputs(a.state.votes(pair))].sum()
                                          for pair in full],atol=1.e-14,rtol=0)
            expect = np.round(np.minimum(p,1-p),13).argmax()
            before = a.mass.copy()
            offer = a.act(menus)
            self.assertEqual(len(menus),66)
            self.assertEqual(offer.ask,expect)
            np.testing.assert_array_equal(before,a.mass)
            a.receipt(None)

    def test_pilot_removes_prior(self):
        prior = np.random.default_rng(511).dirichlet(np.ones(512)).reshape(8,8,8)
        lik = np.arange(1,513).reshape(8,8,8)
        posterior = lik*prior
        posterior /= posterior.sum()
        for axis,part in enumerate(marginals(posterior,prior)):
            expected = np.moveaxis(lik,axis,0).reshape(8,-1).sum(1)/lik.sum()
            np.testing.assert_allclose(part,expected,atol=1.e-13)

    def test_cold_gate_and_unpaid_invariance(self):
        self.assertLess(1.88**18/512,256*.995)
        self.assertGreaterEqual(1.88**19/512,256*.995)
        a = Pilot()
        x = self.x[:3]
        a.begin(x)
        a.finish()
        self.assertFalse(any(len(h.targets) for h in a.hints))
        a.begin(x)
        a.mass.fill(0.)
        a.mass[2,4,5] = 1.
        a.n = 8
        a.finish()
        self.assertEqual([len(m.keys) for m in a.channels],[0,0,0])
        self.assertEqual([len(h.targets) for h in a.hints],[1,1,1])
        np.testing.assert_array_equal(a.stored(x[None]),[[0,8,24]])
        a.begin(x)
        self.assertEqual(a.q,(2,12,29))

    def test_hard_feedback_cap(self):
        a = Capped('soft16')
        a.begin(self.x[:3])
        for p in range(32):
            a.push(p)
        for j in range(48):
            offer = a.act([(80,83),(34,39)])
            a.receipt((j%2==0) if offer.ask is not None else None)
        a.finish()
        self.assertEqual(a.n,16)
        self.assertEqual(a.meter['action'],48)
        self.assertFalse(a.accepted)
        self.assertEqual(a.meter['freeze'],1)

    def test_journal_replay(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/'class.dat'
            a = Archive(p,25817,White())
            c = schedule(25102)[0][0].task
            v = a.handle(dict(op='play',text=list(c.text),signal='train',version=a.version))
            self.assertTrue(v['pending'])
            v = a.handle(dict(op='mark',correct=True,version=a.version))
            a.handle(dict(op='correct',version=v['version']))
            b = Archive(p,25817,White())
            self.assertEqual(a.view(),b.view())
            self.assertEqual(b.view()['paid'],1)
            with self.assertRaises(ValueError):
                a.handle(dict(op='correct',version=a.version))


if __name__=='__main__':
    unittest.main()
