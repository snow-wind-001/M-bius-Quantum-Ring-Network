"""Tests of the receipt trigger and sparse protected retrieval."""
import random
import unittest

from mqr.studies.estuary_scale import COUNT, State
from mqr.studies.estuary_scale_scan import Explorer
from test_estuary_scale import HISTORY, PAIR, question


class ProspectiveScan(unittest.TestCase):
    def test_all_diagnostics_match_online_permitted_reads(self):
        rng = random.Random(21883)
        for mode in ('joint','fifo','grow'):
            p = Explorer(mode)
            p.routes = {str(j):j for j in range(COUNT)}
            for allocated in (8,16,32,8):
                p._change('probe',8,allocated,'placeholder')
                self.assertEqual(len(p.pins),32-allocated)
                for j in range(COUNT):
                    sample = rng.sample(range(100),34)
                    history,pair = sample[:32],tuple(sample[32:])
                    full = State(32)
                    full.start()
                    for point in history:
                        full.observe(point)
                    expected = p.diagnostic(str(j),full.votes(pair))
                    offer = question(p,str(j),history,pair)
                    self.assertFalse(offer.cold or offer.buy)
                    self.assertEqual(offer.choice,expected)
                    p.settle(None)
                    if p.state.width!=allocated:
                        p._change('probe',8,allocated,'placeholder')

    def test_paid_trigger_not_prediction(self):
        p = Explorer('joint')
        q = question(p,'first')
        self.assertTrue(q.buy)
        self.assertEqual((p.live,p.state.width),(8,8))
        p.settle(True)
        self.assertEqual((p.live,p.state.width),(8,8))
        question(p,'first')
        p.settle(False)
        self.assertEqual((p.live,p.state.width,p.state.filled),(8,32,0))
        self.assertFalse(p.routes)
        self.assertEqual(p.events[-1][2],'scan')
        self.assertEqual(p.cost['shadow'],0)
        question(p,'first')
        self.assertEqual(p.cost['shadow'],24)

    def test_no_sweep_on_old_task(self):
        p = Explorer('joint')
        p.routes['old'] = 63
        p._change('install',32,32,'old')
        self.assertEqual((p.state.width,p.live,len(p.values)),(8,8,1))
        before = list(p.events)
        for _ in range(10):
            q = question(p,'old')
            self.assertFalse(q.buy)
            self.assertFalse(q.cold)
            self.assertEqual(p.values[0],HISTORY[0]+1)
            p.settle(None)
            self.assertEqual(p.state.width,8)
        self.assertEqual(p.events,before)
        self.assertEqual(p.cost['pin_reads'],10)

    def test_pin_replaced_by_sweep_and_reconstructed(self):
        p = Explorer('joint')
        p.routes['old'] = 62
        p._change('install',32,32,'old')
        old = question(p,'old')
        p.settle(None)
        for _ in range(64):
            q = question(p,'unknown')
            if not q.buy:
                p.settle(None)
                continue
            p.settle(False)
            if p.trial:
                self.assertEqual(len(p.values),0)
        self.assertEqual((p.live,p.state.width),(8,8))
        self.assertIn(0,p.pins)
        new = question(p,'old')
        self.assertEqual(old,new)

    def test_nonmatching_actions_cannot_consume_unpaid_labels(self):
        p = Explorer('alone')
        p.routes['k'] = 0
        self.assertNotEqual(p.contest().rank[0],0)
        p.start()
        for pnt in HISTORY:
            p.observe(pnt)
        p.offer('k',PAIR)
        with self.assertRaises(ValueError):
            p.settle(False)
        self.assertEqual(p.state.width,8)
        p.settle(None)


if __name__=='__main__':
    unittest.main()
