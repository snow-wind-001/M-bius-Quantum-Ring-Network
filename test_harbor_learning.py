"""Offline E13 semantics, timing, finite-step projection and interactive checks."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.harbor_online import course, SEEDS, truth
from experiments.stride_arena import draw
from mqr.studies.harbor_coach import Coach
from mqr.studies.harbor_prompt import TRIPLES, bodies, texts
from mqr.studies.harbor_rule import Context, Trial, challenge, features, rotation
from mqr.studies.harbor_student import target, identify, project
from mqr.studies.harbor_turn import turn
from mqr.studies.tide_filter import TRI
from mqr.studies.tide_qr import fit
from test_harbor_checkpoint import KEY, ROOT, offer, student, settle
from test_orbit_coach import event_table, render


class LearningTests(unittest.TestCase):
    def test_distinct_questions_and_stage_lengths(self) -> None:
        self.assertEqual(len(set(texts())),360)
        for seed in SEEDS:
            ids, lens, rules = course(seed)
            self.assertEqual((len(ids),len(set(ids)),len(rules),sum(lens)),(80,80,80,64))
            self.assertEqual(lens[:2],[8,8])
            self.assertEqual(sorted(lens[2:]),[5,6,7,9,10,11])
            for t,(a,b,c,exact,direction) in enumerate(rules):
                self.assertEqual(len({a//2,b//2,c//2}),3)
                self.assertEqual(exact,sum(lens[:4])<=t<sum(lens[:6]) or t>=72)
                self.assertIn(direction,(-1,1))
                self.assertEqual(len(TRIPLES[ids[t]]),3)

    def test_phase_and_protected_target_agree_with_batch_including_polarity(self) -> None:
        rng = np.random.default_rng(15777)
        x = rng.choice([-1,1],size=(64,5,4))
        columns = rng.choice(len(TRI),size=25,replace=False)
        f = features(x,columns)
        for j,col in enumerate(columns):
            for op in range(7):
                for d in (-1,1):
                    code = int(d*(7*col+1+op))
                    self.assertEqual(identify(target(code)),code)
                    np.testing.assert_array_equal(rotation(x,code),d*f[:,7*j+op])
        for code in (0,7*len(TRI)+1):
            with self.assertRaises(ValueError):
                target(code)

    def test_wrong_law_can_pass_eighty(self) -> None:
        bits = draw(15812).truth
        a,b = [truth(bits,(0,2,4,is_exact,1)) for is_exact in [False,True]]
        self.assertEqual(float((a==b).mean()),.875)

    def test_challenge_covers_rival_mass(self) -> None:
        rng = np.random.default_rng(15172)
        x = rng.choice([-1,1],size=(32,10))
        for code in (3,-7):
            p = rng.random(20)
            p /= p.sum()
            ids, score = challenge(x,code,p)
            a = x[:,abs(code)-1]*np.sign(code)
            self.assertNotEqual(a[ids[0]],a[ids[1]])
            rivals = np.column_stack((x,-x))
            self.assertAlmostEqual(score,float(p[(rivals[ids]!=a[ids,None]).any(0)].sum()))
            best = max(p[(rivals[[i,j]]!=a[[i,j],None]).any(0)].sum()
                       for i in np.flatnonzero(a>0) for j in np.flatnonzero(a<0))
            self.assertAlmostEqual(score,float(best))

    def test_posterior_and_teaching_confined_to_own_evidence(self) -> None:
        s = student()
        for j in range(8):
            settle(s,j)
        frozen = deepcopy(s.context)
        original = s.trial.p.copy()
        before = s.trial.code
        fail = deepcopy(s)
        for j in range(8,12):
            settle(s,j)
            settle(fail,j,True)
            if j<11:
                np.testing.assert_array_equal(s.trial.p,original)
                self.assertEqual(fail.trial.code,before)
            for other in (s,fail):
                for a,b in zip(other.context.mass+other.context.fast,frozen.mass+frozen.fast):
                    np.testing.assert_array_equal(a,b)
        self.assertTrue(s.index)
        self.assertFalse(fail.index)
        self.assertIn('monitor',fail.ledger[KEY]['reasons'])
        np.testing.assert_array_equal(fail.w[:21],fail.parent.w)

    def test_minimum_evidence_for_early_release(self) -> None:
        ctx = Context('early',np.ones(120)/120,np.ones(120))
        t = Trial(ctx,np.array([0,4,8]))
        with self.assertRaises(RuntimeError):
            ctx.update(t)
        s = student()
        for j in range(12):
            item = settle(s,j)
            if j<2 or 8<=j<=9:
                self.assertEqual(len(item['requested']),2)
        d = s.ledger[KEY]
        self.assertGreaterEqual(d['paid'],8)
        if d['monitor']<7:
            self.assertGreaterEqual(d['gap'],2)

    def test_fixed_and_conditional_orthogonal_charts(self) -> None:
        rng = np.random.default_rng(15153)
        x = rng.normal(size=(16,512))
        y = np.stack([turn(q,1) for q in x])
        np.testing.assert_allclose(y @ y.T,x @ x.T,atol=1.e-11)
        z = np.stack([turn(q,2) for q in x])
        np.testing.assert_allclose((x*x).sum(1),(z*z).sum(1),atol=1.e-11)
        self.assertFalse(np.allclose(x @ x.T,z @ z.T))
        with self.assertRaises(ValueError):
            turn(x[0],3)

    def test_incremental_qr_matches_full_qr(self) -> None:
        rng = np.random.default_rng(15154)
        x = rng.normal(size=(35,42))
        q = np.linalg.qr(x.T,mode='reduced')[0]
        w = rng.normal(size=(24,42))
        for k in range(3):
            r,y = rng.normal(size=(2,42)),rng.normal(size=(2,24))
            d,q = project(q,w,r,y)
            np.testing.assert_allclose(d,fit(w,x,r,y),atol=1.e-10)
            np.testing.assert_allclose(q.T@q,np.eye(q.shape[1]),atol=1.e-12)
            w, x = w+d, np.vstack([x,r])
        with self.assertRaises(ValueError):
            project(q,w,r,y)

    def test_early_release_invalid_calls_do_not_change_student(self) -> None:
        s = student()
        _,_,_,_,_,req,v = offer(s,0)
        self.assertEqual(len(req),2)
        with self.assertRaises(ValueError):
            s.feedback([1,0])
        self.assertEqual(s.paid,0)
        with self.assertRaises(ValueError):
            offer(s,1)
        s.feedback(v)
        with self.assertRaises(RuntimeError):
            s.fork()
        with self.assertRaises(ValueError):
            s.feedback(v)

    def test_live_render_failure_and_failed_reuse_of_receipt(self) -> None:
        s = student()
        source = s.parent
        c = Coach(source,ROOT,event_table())
        ep = draw(15430)
        c.observe(ep.moves.tolist(),True)
        _,q,*_ = offer(s,0)
        text = bodies(KEY)[0]
        with self.assertRaises(ZeroDivisionError):
            c.ask(text,q,lambda score:1/0)
        self.assertTrue(c.status()['staged'])
        result = c.ask(text,q,render)
        with self.assertRaises(ValueError):
            c.feedback('other',[True,True])
        with self.assertRaises(ValueError):
            c.feedback(result['commitment'],[True])
        c.feedback(result['commitment'],[False,True])
        with self.assertRaises(ValueError):
            c.feedback(result['commitment'],[False,True])
        with TemporaryDirectory() as d:
            f = Path(d)/'lesson.e13'
            c.publish(f)
            nxt = Coach(source,ROOT,event_table(),f.read_bytes())
            self.assertEqual(nxt.status()['window'],1)
            self.assertEqual(nxt.status()['paid'],2)
            with self.assertRaises(ValueError):
                Coach(source,ROOT,event_table(),f.read_bytes(),'plain')


if __name__ == '__main__':
    unittest.main()
