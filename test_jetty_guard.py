"""E15 replay checks against a dense active-set oracle and adversarial paid outcomes."""
from __future__ import annotations

from itertools import combinations
import unittest

import numpy as np

from analysis.jetty_guard import contrast
from analysis.jetty_margin import direction_effect
from mqr.studies.buoy_query import Query, WIDTH
from mqr.studies.jetty_guard import SkillGuard, project, transform


def query(raw: list) -> Query:
    values = np.array(raw,float)
    x = np.zeros((len(values),WIDTH))
    x[:,:values.shape[1]] = values
    return Query(np.arange(len(x)),x,False,0)


def offer(reader: SkillGuard, q: Query, accepted: tuple = (0,)) -> bool:
    actions = -np.ones((len(q.indices),32),int)
    actions[list(accepted)] = 1
    index, _, _ = reader.offer(q,actions,7)
    return index in accepted


class ProjectionTests(unittest.TestCase):
    def test_uncapped_metric_and_input_integrity(self) -> None:
        rng = np.random.default_rng(982)
        g = rng.normal(size=13)
        orig = g.copy()
        d, info = project(g,[],[],np.empty(0))
        np.testing.assert_array_equal(g,orig)
        self.assertAlmostEqual(info['cosine'],1.)
        np.testing.assert_allclose(d,orig/np.linalg.norm(orig),atol=1.e-14)
        u = rng.normal(size=(8,13))
        expected = np.linalg.solve(np.eye(13)+4*u.T@u,g)
        np.testing.assert_allclose(transform(g[None],list(u))[0],expected,atol=1.e-13)

    def test_compare_dense_active_set_oracle(self) -> None:
        rng = np.random.default_rng(982)
        for _ in range(35):
            matrix = rng.normal(size=(4,7))
            a = matrix/np.linalg.norm(matrix,axis=1,keepdims=True)
            u = rng.normal(size=(5,7))
            u = u/np.linalg.norm(u,axis=1,keepdims=True)
            g = rng.normal(size=7)
            m = np.linalg.inv(np.eye(7)+4*u.T@u)
            h = m @ g
            raw = h/np.linalg.norm(h)
            slack = rng.uniform(0.,.25,size=len(a))
            candidates = []
            for n in range(len(a)+1):
                for indices in combinations(range(len(a)),n):
                    subset = a[list(indices)]
                    lam = np.linalg.solve(subset @ m @ subset.T,
                                          -slack[list(indices)]-subset @ raw)
                    d = raw+m @ subset.T @ lam
                    if lam.min(initial=0.)>=-1.e-11 and (a @ d + slack).min()>=-1.e-11:
                        candidates.append(d/max(1.,np.linalg.norm(d)))
            self.assertTrue(candidates)
            step, info = project(g,list(u),list(a),slack)
            self.assertFalse(info['blocked'])
            self.assertGreaterEqual(step @ g,-1.e-11)
            np.testing.assert_allclose(step,candidates[0],atol=1.e-9,rtol=0.)

    def test_margin_moves_where_equalities_freeze_and_duplicates_are_safe(self) -> None:
        a = np.array([1.,0.])
        g = -a
        free = project(g,[],[],np.empty(0))[0]
        margin, info = project(g,[],[a,a],np.array([.5,.2]))
        equal = project(g,[],[a,a],np.array([0.,0.]),True)[0]
        np.testing.assert_allclose(free,[-1.,0.])
        np.testing.assert_allclose(margin,[-.2,0.],atol=1.e-10)
        np.testing.assert_allclose(equal,[0.,0.],atol=1.e-10)
        self.assertTrue(info['conflict'])
        self.assertFalse(info['blocked'])
        with self.assertRaises(ValueError):
            project(g,[],[a],np.array([-.1]))

    def test_different_preconditioner_changes_direction(self) -> None:
        u = np.array([-1.,0.])
        g = np.ones(2)
        model = SkillGuard()
        model.memory = [u]
        self.assertEqual(len(model.select(-g)),0)
        step, _ = project(g,model.select(g),[],np.empty(0))
        self.assertAlmostEqual(step[1]/step[0],5.)
        self.assertAlmostEqual(np.linalg.norm(step),1.)


class SkillGuardTests(unittest.TestCase):
    def test_commit_then_learn_only_from_unique_paid_contrasts(self) -> None:
        model = SkillGuard()
        q = query(np.eye(3).tolist())
        decision = offer(model,q,(1,))
        self.assertFalse(decision)
        self.assertEqual(model.clock,0)
        self.assertFalse(np.any(model.w))
        with self.assertRaises(RuntimeError):
            offer(model,q)
        out = model.settle(decision)
        self.assertFalse(out['enrolled'])
        self.assertEqual(len(model.memory),1)
        np.testing.assert_allclose(model.memory[0][:3],np.array([-1.,2.,-1.])/np.sqrt(6))
        model.settle(offer(model,q,(1,2)))
        self.assertEqual(len(model.memory),1)
        for _ in range(20):
            model.settle(offer(model,q))
        self.assertEqual(len(model.memory),16)

    def test_finite_floor_applies_to_third_competitor(self) -> None:
        q = query(np.eye(3).tolist())
        competitor = query([[0.,0.,1.],[0.,0.,-1.]])
        for policy in ('margin','equal','free'):
            reader = SkillGuard('none',policy)
            self.assertTrue(reader.settle(offer(reader,q))['enrolled'])
            initial = q.features @ reader.w
            for _ in range(7):
                effect = reader.settle(offer(reader,competitor))
                self.assertLess(effect['drift'],1.e-9)
                z = q.features @ reader.w
                gaps = z[0]-z[1:]
                start = initial[0]-initial[1:]
                if policy=='margin':
                    self.assertTrue(np.all(gaps >= .5*start-1.e-9))
                if policy=='equal':
                    np.testing.assert_allclose(gaps,start,atol=1.e-10)
            if policy=='free':
                self.assertEqual(z.argmax(),2)
            if policy=='margin':
                self.assertAlmostEqual(gaps[-1],.5*start[-1])

    def test_ambiguous_or_tied_decisions_not_enrolled(self) -> None:
        model = SkillGuard()
        tied = query([[1.,1.],[1.,1.]])
        effect = model.settle(offer(model,tied))
        self.assertFalse(effect['enrolled'])
        self.assertFalse(model.memory)
        self.assertEqual(effect['step'],0.)
        q = query([[1.,0.],[0.,1.]])
        effect = model.settle(offer(model,q,(0,1)))
        self.assertFalse(effect['enrolled'])
        self.assertFalse(model.anchors)

    def test_offline_timing_and_boolean_contract(self) -> None:
        for replay in (False,True):
            model = SkillGuard(replay=replay)
            q = query(np.eye(2).tolist())
            self.assertTrue(offer(model,q))
            with self.assertRaises(ValueError):
                model.settle(True,admit=None if replay else True)
            with self.assertRaises(ValueError):
                model.settle(1,admit=True if replay else None)
            model.settle(True,admit=False if replay else None)
            self.assertEqual(len(model.anchors),int(not replay))
            with self.assertRaises(ValueError):
                model.settle(True,admit=False if replay else None)

    def test_shadow_step_never_mutates_the_committed_student(self) -> None:
        reader = SkillGuard()
        q = query([[1.,0.],[0.,1.]])
        verdict = offer(reader,q)
        record = dict(candidates=[0,1],seen=[1,-1],choice=0,correct=True)
        pending = reader.pending
        first = direction_effect(reader,verdict,[(q,record)])
        self.assertEqual(first[:2],[0.,0.])
        self.assertIs(reader.pending,pending)
        self.assertEqual(reader.clock,0)
        self.assertFalse(reader.memory or reader.anchors or reader.values)
        self.assertFalse(reader.w.any())
        reader.settle(verdict)
        self.assertEqual(len(reader.anchors),1)
        self.assertEqual(len(reader.memory),1)

    def test_speed_requires_retention(self) -> None:
        row = dict(fee=2,joint=1,passed=1.,online=1.,step=1.,bytes=2,unreached=0,
                   forget=0.,final_min=1.,final={f:[1.] for f in 'ABNUHZR'})
        people = [{'a':dict(row,fee=1),'b':row} for _ in range(32)]
        self.assertTrue(contrast(people,'a','b')['support'])
        people[0]['a']['joint'] = 0
        self.assertFalse(contrast(people,'a','b')['support'])


if __name__=='__main__':
    unittest.main()
