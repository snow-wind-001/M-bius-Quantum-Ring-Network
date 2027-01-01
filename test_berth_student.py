"""Offline structural, numerical and causal checks for the E37 learner."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments import berth_clarify as check, berth_run as run
from mqr.studies import berth_student as study
from mqr.studies.arc_engine import L,R

env = run.env


class BerthTests(unittest.TestCase):
    def test_temporal_rotation_and_overwrite(self):
        np.testing.assert_array_equal(study.TURN.T @ study.TURN,np.eye(4))
        ring = study.SnapshotRing()
        direct = study.SnapshotRing(True)
        b = env.GoBoard(10)
        d = study.Delay(8)
        with self.assertRaises(ValueError):
            ring.read(0)
        snapshots = []
        for p in range(40):
            b.play(p)
            d.push(p)
            if p>=7 and p%4==3:
                snapshots.insert(0,(b.board.copy(),d.rows.copy()))
                for memory in (ring,direct):
                    memory.push(b,d)
                    for t,row in enumerate(snapshots[:3]):
                        a,recent = memory.read(t)
                        self.assertEqual((a.board,recent.rows),row)
        with self.assertRaises(ValueError):
            ring.push(b,d)
        with self.assertRaises(ValueError):
            ring.read(3)

    def test_spatial_views_include_edges(self):
        b,d = env.beginning(100,0,None)
        points = [0,9,90,99,*range(10,22)]
        single = {}
        for view in (1,2):
            actual = study.design(b,d,points,view)
            for i,p in enumerate(points):
                for q in env.neighbors(p,view):
                    if q not in single:
                        ids = [q]+[k for k in range(17) if k!=q][:15]
                        single[q] = study.design(b,d,ids,0)[0]
                expected = np.mean([single[q] for q in env.neighbors(p,view)],0)
                np.testing.assert_allclose(actual[i],expected,atol=1.e-12)

    def test_seventh_write_is_a_new_block(self):
        rng = np.random.default_rng(370)
        m = study.Archive()
        expected = []
        for j in range(13):
            v = rng.normal(size=(1+j%4,study.D))
            expected.append(v)
            m.add((j,),v[0],v[1:])
            self.assertEqual(len(m.blocks),1+j//6)
            for k,row in enumerate(expected):
                w,r = m.read((k,))
                np.testing.assert_allclose(np.vstack((w,r)),row,rtol=0.,atol=2.e-14)
        with self.assertRaises(ValueError):
            m.add((12,),v[0],v[1:])

    def test_protected_novelty_and_nonzero_steps(self):
        rng = np.random.default_rng(374)
        s = study.Field('keep')
        s.begin(('first',))
        x = rng.normal(size=(16,study.D))*.2
        before = s.w.copy()
        with self.assertRaises(ValueError):
            s.learn(x,[0]*15+[3])
        np.testing.assert_array_equal(s.w,before)
        self.assertEqual(len(s.cards),0)
        self.assertGreater(s.learn(x,list(range(16)))[0],0.)
        self.assertEqual(s.seal(),1)
        self.assertEqual(s.cards,[])
        s.begin(('second',))
        c = s.c.copy()
        w = s.w.copy()
        x = rng.normal(size=x.shape)*.1
        f = x[R]-x[L]
        z = s.z
        h = z.T @ s.h @ z
        v = 1/(480*np.cosh(2*f@s.w)**2)
        update = z.T @ ((f.T*v) @ f) @ z
        expected = np.linalg.slogdet(h+update)[1]-np.linalg.slogdet(h)[1]
        self.assertAlmostEqual(s.value(x),expected,places=10)
        self.assertGreater(s.learn(x,list(range(15,-1,-1)))[0],0.)
        np.testing.assert_allclose(c@s.w,c@w,atol=1.e-12)
        np.testing.assert_allclose(c@s.recall(('first',)),c@w,atol=1.e-12)

    def test_balanced_courses_and_phrase_banks(self):
        for seed in env.SEEDS:
            tasks = env.curriculum(seed)
            self.assertEqual({row[0] for row in tasks},set(env.AXES))
            for i in (0,3,6):
                for j in range(2):
                    self.assertEqual({r[0][j] for r in tasks[i:i+3]},set(range(3)))
            self.assertFalse({w for _,ws,_ in tasks for w in ws}&{w for _,_,ws in tasks for w in ws})
        for seed in check.SEEDS:
            tasks = check.courses(seed)
            for k in (0,1):
                self.assertEqual(len({r[1][k] for r in tasks}),9)

    def test_pre_action_queries_and_no_unpaid_receipts(self):
        s = study.Field('keep')
        task = env.curriculum(37101)[0]
        s.begin(task[1])
        history = []
        def judge(_,moves,lag,pts,ops):
            self.assertIn(len(moves),env.TIMES)
            self.assertEqual(s.updates,len(history))
            history.append(len(moves))
            return [list(range(16))]
        with patch.object(env,'referee',judge),patch.object(s,'value',side_effect=[0.,9.,0.,9.]):
            game = run.play(37101,s,0,0,task,False,dict(zip(task[1],task[0])),
                            None,None,False,None)
        self.assertEqual(game['history'][-2:],[100,100])
        self.assertEqual(history,[24,40])
        self.assertEqual(s.updates,2)
        for depth,event in zip(env.TIMES,game['events'],strict=True):
            self.assertEqual(event['ranks'] is not None,depth in history)
            self.assertEqual(game['history'][depth],event['points'][event['act']])

    def test_competing_interpretations_use_the_same_weights(self):
        x = np.zeros((16,study.D))
        x[:,0] = np.arange(16)
        w = np.eye(1,study.D)[0]
        for k,expected in ((1.,1.),(0.,.5),(-1.,0.)):
            self.assertEqual(check.fit_score([(k*x,list(range(16)))],w),expected)
        self.assertEqual(check.fit_score([(x,[1]*16)],w),.5)
        probe = check.Probe(37000)
        probe.begin(('a',))
        probe.probe = True
        with patch.object(study.Field,'value',return_value=0.):
            self.assertEqual(probe.value(x),run.PRICE)
            self.assertEqual(probe.offer,0.)
            self.assertEqual(probe.value(x),0.)


    def test_each_old_course_tracks_its_own_future(self):
        from analysis import berth_clarify_score as stats
        n = len(check.SEEDS)
        scores = np.broadcast_to((65+np.arange(9))[None,:,None],(n,9,env.N))
        full = np.full_like(scores,100)
        old = np.repeat(scores[:,:,None,:],9,axis=2)
        flag = np.ones((n,9),bool)
        def summarize():
            row = (scores,scores,old,full,flag,flag,flag,~flag,~flag)
            with patch.object(stats,'DRAWS',8):
                values = stats.compute({k:row for k in check.ARMS})
            return values['estimate']['keep']['all']['worst'][0]
        self.assertEqual(summarize(),0.)
        old[:,3,6,:] -= 4
        self.assertAlmostEqual(summarize(),.04/8)


if __name__=='__main__':
    unittest.main()
