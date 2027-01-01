"""Offline controls for the frozen-status E10 consolidation experiment."""
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from experiments import orbit_consolidate as oc


class OrbitConsolidationTests(unittest.TestCase):
    def test_paid_windows_shared_and_reordered(self) -> None:
        for seed in oc.SEEDS:
            order = oc.schedule(seed, 20)
            self.assertEqual(order, oc.schedule(seed, 20))
            rows = np.asarray(order).reshape(32, 20)
            for j, row in enumerate(rows):
                np.testing.assert_array_equal(np.sort(row), np.arange(20)+20*(j % 2))
            np.testing.assert_array_equal(np.bincount(rows.ravel()), np.full(40, 16))

    def test_soften_only_correct_teacher(self) -> None:
        hard = torch.tensor([0., 1., 1., 0., 0., 1.])
        delta = torch.tensor([-1., 1., -2., 2., 0., 0.])
        target = oc.mix(hard, delta)
        torch.testing.assert_close(target[:2], .9*hard[:2]+.1*delta[:2].sigmoid())
        torch.testing.assert_close(target[2:5], hard[2:5])
        self.assertAlmostEqual(float(target[5]), .95)
        with self.assertRaises(ValueError):
            oc.mix(hard, delta[:1])

    def test_forward_kl_direction_and_gradient(self) -> None:
        ref = torch.tensor([[.7, .2, .1], [.5, .45, .05]], dtype=torch.float64)
        logits = torch.zeros_like(ref, requires_grad=True)
        loss = oc.forward_kl(ref.log(), logits)
        torch.testing.assert_close(loss, (ref*torch.log(3*ref)).sum()/2)
        loss.backward()
        torch.testing.assert_close(logits.grad, (1/3-ref)/2)
        self.assertAlmostEqual(float(oc.forward_kl(ref.log(), ref.log())), 0., places=12)

    def test_no_training_sentinels(self) -> None:
        anchors = {s.casefold() for group in oc.UNLABELLED for s in group}
        self.assertEqual(len(anchors), 16)
        self.assertFalse(anchors.intersection(t.casefold() for t in oc.check.SENTINELS))

    def test_must_beat_both_hard_arms_and_preserve_unseen_prompts(self) -> None:
        rows = {f'{w}-{q}': dict(teacher_binary=.94,
                                 **{a:dict(full=.9 if a == 'distill_kl' else .8) for a in oc.ARMS})
                for w in ('standard', 'H0', 'H1', 'H2') for q in oc.core.RULES}
        probe = {a:dict(flips=1, mean_kl=.05) for a in oc.ARMS}
        g = oc.gate(rows, probe)
        self.assertTrue(g['pass_all'])
        self.assertFalse(g['deployed'])
        rows['standard-0']['teacher_binary'] = .96
        self.assertFalse(oc.gate(rows, probe)['tests']['old'])
        rows['H1-0']['distill_kl']['full'] = .79
        self.assertFalse(oc.gate(rows, probe)['tests']['rewrite'])
        for row in rows.values():
            row['hard_kl']['full'] = .9
        self.assertFalse(oc.gate(rows, probe)['tests']['advantage'])
        probe['distill_kl']['mean_kl'] = .051
        self.assertFalse(oc.gate(rows, probe)['tests']['sentinel'])

    def test_archived_grades_if_available(self) -> None:
        for seed in oc.SEEDS:
            path = oc.core.RESULTS/f'orbit_consolidate_{seed}.json'
            if not path.exists():
                continue
            run = json.loads(path.read_text())
            self.assertEqual(oc.gate(run['terminal'], run['sentinel']), run['gate'])
            self.assertEqual((run['paid'], run['presentations']), (320, 10240))
            self.assertEqual(run['sources']['experiments/orbit_consolidate.py'],
                             oc.core.sha256(Path(oc.__file__)))
            for arm, item in run['train'].items():
                self.assertEqual([r[0] for r in item['trace']], oc.schedule(seed, 20))
                self.assertEqual(item['anchor_presentations'], 0 if arm == 'hard' else 2560)
            for row in run['terminal'].values():
                self.assertEqual(len(row['truth']), 128)
                target = np.where(np.asarray(row['truth']) > 0, *run['token_ids'])
                for arm in oc.ARMS:
                    self.assertEqual(row[arm]['full'], np.mean(target == row[arm]['argmax']))


if __name__ == '__main__':
    unittest.main()
