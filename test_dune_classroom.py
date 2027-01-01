"""Offline validation of E28 decision timing, transitive exceptions and classroom storage."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


from experiments.dune_classroom import Reviewed, validate
from experiments.dune_live import WORDS
from experiments.dune_study import judge
from mqr.studies.dune_agent import FULL, INV, rotate
from mqr.studies.dune_consensus import Consensus, independent_paths
from mqr.studies.dune_early import Early
from mqr.studies.dune_forest import Forest


class Bot:
    def reply(self, board):
        return min(board.legal_moves(include_pass=False))


class GraphTest(unittest.TestCase):
    def test_edge_disjoint_and_majority(self):
        g = {'A':{'B':1,'C':1,'D':3},'B':{'E':1},'C':{'E':1},'D':{'E':3},'E':{}}
        g['D']['E'] = 0
        s = Consensus()
        for u, row in g.items():
            for v, k in row.items():
                s.maps.setdefault(u,{})[v] = k
                s.maps.setdefault(v,{})[u] = INV[k]
        self.assertEqual(s.panel('A','E'),(2,2,3))
        from experiments.buoyant_followup import rotated
        s.begin('A','E',rotated()[WORDS[0]])
        self.assertEqual(s.guess.best%8,2)
        self.assertEqual(s.mask,FULL)
        self.assertTrue(s.audit[-1][1])
        self.assertEqual(independent_paths(s.maps,'A','Z'),[])
        with self.assertRaises(ValueError):
            independent_paths(s.maps,'B','B')

    def test_shared_bottleneck_counts_once(self):
        g = {'A':{'B':1,'C':1},'B':{'D':2},'C':{'D':3},'D':{'E':2}}
        self.assertEqual(len(independent_paths(g,'A','E')),1)

    def test_collision_never_changes_old_path(self):
        from experiments.buoyant_followup import rotated
        s = Forest()
        s.maps = {'A':{'B':1},'B':{'A':3,'C':1},'C':{'B':3}}
        s.begin('A','C',rotated()[WORDS[0]])
        self.assertEqual(rotate(s.path),2)
        # Inject a complete course-end mask to isolate the registration operation.
        s.mask,s.paid = 1<<7,1
        s.finish()
        self.assertNotIn('C',s.maps['A'])
        self.assertEqual(s.shortcuts['A','C'],7)
        self.assertEqual(s.shortcuts['C','A'],INV[7])
        self.assertEqual(s.count['conflict'],1)
        self.assertEqual(s.infer('A','C',rotated()[WORDS[0]]),7)
        validate(s)

    def test_early_challenge_and_no_unpaid_updates(self):
        from experiments.buoyant_followup import rotated
        from mqr.studies.dune_agent import candidates
        s = Early()
        s.maps = {'A':{'B':1},'B':{'A':3,'C':1},'C':{'B':3}}
        s.credits['A'] = (2,0)
        s.begin('A','C',rotated()[WORDS[0]])
        s.open()
        for i in range(32):
            s.push(i)
        pair = next((a,b) for a in range(100) for b in range(a+1,100)
                    if 0<candidates(s.state,(a,b),s.mask)<s.mask)
        _,buy = s.offer(pair)
        self.assertTrue(buy)
        s.settle(None)
        self.assertEqual(s.mask,FULL)
        s.finish()
        self.assertFalse(s.words)
        self.assertFalse(s.shortcuts)

    def test_partial_cannot_contradict_joint_registration(self):
        s = Forest()
        s.partial['A','B',b'cue'] = FULL ^ (1<<5)
        s.words[b'cue'] = 0
        validate(s)
        s.shortcuts['A','B'] = 5
        with self.assertRaises(ValueError):
            validate(s)


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/'test.dat'
        self.room = Reviewed(self.path,28901,Bot())

    def act(self, op, **kwargs):
        return self.room.handle(dict(op=op,version=self.room.version,**kwargs))

    def play(self, u, v, t, code, wrong=False, test=False):
        first = True
        for g in range(1 if test else 2):
            for _ in range(16):
                r = self.act('play',text=[u,v,t],signal='test' if test else 'teach')
                if test:
                    self.assertFalse(r['pending'])
                if r['pending']:
                    a = r['last']
                    x = self.room.tutor.board.move_history[:32+2*(r['turn']-1)]
                    ok = judge(x,a['pair'],code)==a['a']
                    if wrong and not first:
                        self.act('skip')
                    else:
                        self.act('mark',correct=not ok if wrong else ok)
                    first = False
            if not g and not test:
                self.act('next')
        self.assertTrue(self.room.view()['done'])

    def test_earlier_mistake_cannot_be_committed_with_new_conflict(self):
        self.play('A','B',WORDS[0],0,wrong=True)
        self.act('accept')
        self.play('A','B',WORDS[6],8)
        self.act('accept')
        self.play('C','D',WORDS[0],0)
        before = self.path.read_bytes()
        version = self.room.version
        with self.assertRaisesRegex(ValueError,'旧判词'):
            self.act('accept')
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(version,self.room.version)
        self.act('discard')
        self.play('A','B',WORDS[0],0,test=True)
        self.act('discard')

    def test_recovery_fee_and_blind(self):
        self.play('A','B',WORDS[0],0)
        saved = self.act('accept')
        clone = Reviewed(self.path,1,Bot())
        self.assertEqual(clone.version,self.room.version)
        self.play('A','C',WORDS[6],9,test=True)
        with self.assertRaises(ValueError):
            self.act('accept')
        r = self.act('discard')
        for key in ('paid','tree','other','bytes','bank'):
            self.assertEqual(saved[key],r[key])
        self.assertEqual(self.room.version,Reviewed(self.path,1,Bot()).version)

    def test_replay_after_change_and_disk_failure(self):
        while not self.act('play',text=['A','B',WORDS[0]],signal='teach')['pending']:
            pass
        self.act('mark',correct=True)
        before = sha256(self.path.read_bytes()).hexdigest()
        with patch('experiments.keel_live.os.replace',side_effect=OSError):
            with self.assertRaises(OSError):
                self.act('correct')
        self.assertEqual(sha256(self.path.read_bytes()).hexdigest(),before)
        r = self.act('correct')
        self.assertFalse(r['last']['mark'])
        self.assertEqual(r['paid'],1)
        self.assertEqual(self.room.version,Reviewed(self.path,1,Bot()).version)
        with self.assertRaises(ValueError):
            self.act('correct')


if __name__=='__main__':
    unittest.main()
