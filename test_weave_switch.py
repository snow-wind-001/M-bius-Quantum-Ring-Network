"""Deterministic checks for second-cohort routing, audit and replayable teaching."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.weave_switch import schedule
from mqr.studies.factor_student import Book
from mqr.studies.weave_checkpoint import dump, load
from mqr.studies.weave_coach import Coach, resume
from mqr.studies.weave_named import Named, owner
from mqr.studies.weave_switch import Library, SwitchLesson
from test_compose_coach import EVENT, MOVES
from test_compose_student import trained, STATES, QUERIES, BITS
from test_weave_coach import VERSION


class WeaveSwitchTests(unittest.TestCase):
    def test_return_invariant_no_sign_repetition(self) -> None:
        for seed in range(9301,9333):
            a,b,labels,names = schedule(seed)
            self.assertEqual(len(set(names)),32)
            self.assertEqual(len(np.unique(labels*labels[:,:1],axis=0)),32)
            for k, table in enumerate(labels):
                u,v = (b if 12<=k<20 or k>=28 else a).T
                np.testing.assert_array_equal(table[u],table[v])
                self.assertEqual(table.sum(),0)

    def test_audit_and_repair_respond_to_conflict(self) -> None:
        bank = Library(Book(trained()), 'banks',9301)
        for i in range(16):
            bank.same[i,i^1]=12
        trial = SwitchLesson(bank)
        for j in range(6):
            margin, mask = trial.action(np.arange(16), QUERIES[4+int(j==5)])
            verdicts=((margin[mask]>=0)==(BITS[mask,3]>0)).tolist()
            trial.feedback(verdicts)
            if j==3:
                self.assertTrue(trial.alarm)
                self.assertEqual(trial.event,'add')
            if j==4:
                self.assertEqual(mask.sum(),4)
                self.assertTrue((trial.counts>0).all())
        self.assertEqual(trial.result['action'],'add')
        self.assertEqual(trial.result['paid'],24)
        self.assertEqual(len(bank.banks),2)
        self.assertEqual(bank.current,1)
        self.assertEqual(bank.banks[0][0][0,1],12)
        self.assertEqual(bank.different[0,1],1)
        self.assertEqual(bank.fresh(),'add')
        bank.last_used=[0,1,2]
        self.assertEqual(bank.fresh(),'replace')
        self.assertEqual(bank.current,0)

    def test_alias_ambiguity_and_fallback(self) -> None:
        tokens=[['pebble','rule'],['maple','rule']]
        self.assertIsNone(owner(tokens[:1],'Pebble rule'))
        self.assertEqual(owner(tokens,'PEBBLE rule'),0)
        self.assertIsNone(owner(tokens,'Maple and Pebble'))
        self.assertIsNone(owner(tokens,'A small stone rule'))
        self.assertIsNone(owner(tokens,'What rule?'))
        # Names select stored meaning even if negation would require a different rule.
        self.assertEqual(owner(tokens,'Do not use the Pebble rule.'),0)

    def test_named_restart_and_replay_rejects_changed_witness(self) -> None:
        with TemporaryDirectory() as folder:
            source=Named(Book(trained()),9511)
            coach=Coach(source,EVENT,VERSION)
            path=Path(folder)/'new.e9'
            for k, name in enumerate(['Lark','Flint']):
                coach.begin()
                for j in range(6):
                    q=QUERIES[4+2*k+int(j==5)]
                    text=('Use ' if j<5 else 'Apply ')+name+' rule'
                    scores,idx=coach.action(MOVES.tolist(),q,teach=True,text=text)
                    truth=BITS[:,k]
                    coach.feedback(((scores[idx]>=0)==(truth[idx]>0)).tolist())
                status=coach.publish(path)
                self.assertEqual(status['operation'],'add')
                self.assertEqual(status['mode'],'banks')
            restored=resume(path.read_bytes(),VERSION)
            self.assertEqual(restored.aliases,[['lark','rule'],['flint','rule']])
            state=STATES[4]
            np.testing.assert_array_equal(restored.response(state,QUERIES[9],'Flint?'),
                                          restored.score(state,QUERIES[6]))
            np.testing.assert_array_equal(restored.response(state,QUERIES[9],'No names'),
                                          restored.book.score(state,QUERIES[9]))
            self.assertEqual(dump(restored,VERSION),path.read_bytes())
            changed=deepcopy(restored)
            changed.log[0]['trace'][2]['answers'][0]*=-1
            with self.assertRaises(ValueError):
                dump(changed,VERSION)
            corrupt=deepcopy(restored)
            corrupt.same[1,3]+=1
            with self.assertRaises(ValueError):
                dump(corrupt,VERSION)
            with self.assertRaises(ValueError):
                load(path.read_bytes()[:-1],VERSION)

    def test_replay_archive_matches_supplement(self) -> None:
        root=Path(__file__).resolve().parent/'analysis/results'
        totals=json.loads((root/'weave_replay.json').read_text())['totals']
        study=json.loads((root/'weave_switch.json').read_text())['totals']['banks']
        for before,after in [('paid','paid'),('windows','steps'),('accepted','registered')]:
            self.assertEqual(study[before],totals[after])


if __name__=='__main__':
    unittest.main()
