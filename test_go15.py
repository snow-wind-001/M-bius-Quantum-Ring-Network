"""Behavioral invariants for separated observation time, thinking depth and storage."""
import random
import unittest

import torch

from experiments import go15_online as online
from experiments.go15_memory import MoveCache
from experiments.go15_controls import SharedTransformer
from mqr.go_research import RuleBatch
from mqr.studies.go_replay import PackedPairReplay
from mqr.studies.go_tactics import TacticalReader,TacticalWorkHead,problems,classify,pursuit


class Go15Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.problems=problems(12,random.Random(407),set())

    def test_depth_preserves_observation_and_candidate_permutation(self):
        agent,encoder=online.build(407,"spatial")
        reader=TacticalReader(agent,encoder)
        examples=self.problems[:2]
        _,state=reader.observe([p.previous for p in examples])
        observed,state=reader.observe([p.board for p in examples],state)
        stored=[h.clone() for h in state.rings]
        evidence=reader.mark(observed,torch.tensor([p.target for p in examples]))
        before=evidence.clone()
        moves=torch.tensor([p.moves for p in examples])
        for head in (TacticalWorkHead(),SharedTransformer()):
            head.eval()
            with torch.no_grad():
                deep=head(evidence,moves,8)
                torch.testing.assert_close(deep[0],head(evidence,moves,1)[0])
                torch.testing.assert_close(deep[-1].flip(1),head(evidence,moves.flip(1),8)[-1])
        self.assertTrue(torch.equal(before,evidence))
        self.assertTrue(all(torch.equal(h,v) for h,v in zip(stored,state.rings)))

    def test_certificates_and_aliased_legal_candidates(self):
        for p in self.problems:
            actual=p.previous.copy()
            actual.play(p.target)
            self.assertEqual(actual.position_key(),p.board.position_key())
            self.assertTrue(all(actual.is_legal(a) for a in p.moves))
            self.assertEqual(classify(actual,p.target,p.moves,p.depth),(p.label,p.depth))
            self.assertIsNone(classify(actual,p.target,p.moves,p.depth-1))
            self.assertEqual(classify(actual,p.target,p.moves[::-1])[0],1-p.label)

    def test_no_legal_attack_consumes_search_horizon(self):
        from mqr.go import GoBoard
        board=GoBoard.from_stones(5,white=[p for p in range(25) if p not in (6,18)],to_play=1)
        self.assertEqual(pursuit(board,0,-1,0),(0,0))
        self.assertEqual(pursuit(board,0,-1,1),(-1,1))

    def test_mixed_stream_conserves_rows_and_orders(self):
        def batch(nums):
            feature=torch.tensor(nums).reshape(1,-1,1)
            return RuleBatch(feature,feature.flatten(),feature.flatten().float())
        result=online.mixed(batch([0,1,2,3]),batch([4,5]))
        self.assertEqual(result.queries.tolist(),[0,4,1,2,5,3])
        self.assertTrue(torch.equal(result.features.flatten(),result.queries))

    def test_packed_reservoir_roundtrip_and_bounded_storage(self):
        generator=torch.Generator().manual_seed(901)
        xs=torch.zeros(2,2,306)
        xs[:,:,:300]=torch.randint(2,(2,2,300),generator=generator).float()
        xs[:,:,300:]=torch.randn(2,2,6,generator=generator)
        batch=RuleBatch(xs,torch.tensor([99,99]),torch.tensor([1.,0.]))
        replay=PackedPairReplay(1,19)
        replay.add_pair(batch)
        output=replay.get([0])
        for actual,expected in zip((output.features,output.queries,output.labels),
                                   (batch.features,batch.queries,batch.labels)):
            self.assertTrue(torch.equal(actual,expected))
        for _ in range(20):
            replay.add_pair(batch)
        self.assertEqual(replay.tensor_bytes,252)
        self.assertEqual(replay.seen,21)

    def test_identity_adjoint_and_fifo_eviction(self):
        agent,_=online.build(401,"identity")
        x=torch.randn(1,306)
        p=torch.randn(1,1600)
        q=torch.randn_like(p)
        self.assertAlmostEqual(float((agent.core.carry(2,p,x)*q).sum()),
            float((p*agent.core.carry(2,q,x,transpose=True)).sum()),places=4)
        cache=MoveCache(5,1)
        for i in range(8):
            cache.push(torch.tensor([i]))
        self.assertEqual(cache.query(0,4,3,0),1.)
        self.assertEqual(cache.query(0,5,2,0),.5)


if __name__=="__main__":
    unittest.main()
