"""Offline checks for E18 shuffled number phrases and precommitted transfer votes."""

from __future__ import annotations

import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiments import sound_count_check as count
from experiments.sound_confirm import Check, PLAIN, PRESSURE, SEEDS, permute
from experiments.sound_novel import infer, run
from mqr.studies.sound_agent import Record


def student(kind: str = "checked") -> Check:
    """A learner with prior addresses and directions, but no current receipts."""
    learner = Check(lambda _: SimpleNamespace(logit=0.), dict(zip(PLAIN, range(8))), kind)
    learner.address.update({"east": 0, "west": 1})
    learner.polarity["near"] = 0
    learner.formula = (1, 0)
    for p in [88, 11] * 4:
        learner.observe(p)
    return learner


class ConfirmTests(unittest.TestCase):
    def test_private_permutation_and_returning_composition(self) -> None:
        orders = set()
        for seed in SEEDS:
            complete, order, law = permute(seed, "affine", PLAIN)
            broken, new_order, previous = permute(seed, "break", PLAIN)
            self.assertEqual((order, law), (new_order, previous))
            self.assertEqual(complete[:6], broken[:6])
            self.assertEqual(complete[10:], broken[10:])
            self.assertEqual(complete[10], complete[0])
            words = tuple(s[0].key[2] for s in complete[2:10])
            self.assertEqual(set(words), set(PLAIN))
            self.assertFalse(set(words[:4]) & set(words[4:]))
            orders.add(words)
            address = {task.key[1]: task.lag for task in complete[0]}
            for group, word in zip(complete[2:10], words):
                shift = (law[0] * PLAIN.index(word) + law[1]) % 8
                for t in group:
                    self.assertEqual(t.key[2], word)
                    self.assertEqual(t.lag, (address[t.key[1]] + shift) % 8)
            self.assertEqual([t.lag for t in complete[11]], [t.lag for t in complete[3]])
            self.assertFalse({t.key for t in complete[11]} & {t.key for t in complete[3]})
        self.assertGreater(len(orders), 1)

    def test_styles_change_text_only(self) -> None:
        for domain in ("affine", "random", "break"):
            simple, order, law = permute(18503, domain, PLAIN)
            implicit, other, same_law = permute(18503, domain, PRESSURE)
            self.assertEqual((order, law), (other, same_law))
            for first, second in zip(simple, implicit):
                for x, y in zip(first, second):
                    self.assertEqual((x.key[:2], x.lag, x.sign), (y.key[:2], y.lag, y.sign))
                    if x.key[2]:
                        self.assertEqual(PLAIN.index(x.key[2]), PRESSURE.index(y.key[2]))

    def test_four_equal_parity_counts_are_ambiguous(self) -> None:
        for a in (1, 3, 5, 7):
            for b in range(8):
                for inputs in ((0, 2, 4, 6), (1, 3, 5, 7), (0, 2, 4, 7)):
                    evidence = [(x, (a * x + b) % 8) for x in inputs]
                    mixed_parity = len({x % 2 for x in inputs}) == 2
                    self.assertEqual(infer(evidence), (a, b) if mixed_parity else None)

    def test_votes_cross_addresses_and_precede_receipts(self) -> None:
        learner, word = student(), PLAIN[0]
        for i, root in enumerate(("east", "west")):
            decision = learner.offer("near", root, word, (0, 99))
            self.assertTrue(decision.buy)
            observed_word, proposed, votes = learner.expected
            self.assertEqual((observed_word, proposed), (word, 0))
            np.testing.assert_array_equal(votes, (np.arange(8) + i) % 2)
            frozen = votes.copy()
            # Actual board events arrive before the verdict. They cannot change the ballot.
            learner.observe(41)
            learner.observe(42)
            np.testing.assert_array_equal(learner.expected[2], frozen)
            learner.settle(bool(decision.choice == frozen[1]))
            np.testing.assert_array_equal(learner.support[word], (i + 1) * (np.arange(8) % 2))
            self.assertEqual(word in learner.disabled, i == 1)
            self.assertIsNone(learner.expected)
            if i == 0:
                learner.clear_board()
                for p in [88, 11] * 4:
                    learner.observe(p)
        self.assertEqual(learner.components(("near", "east", word)), (None, 0))
        self.assertEqual(learner.components(("near", "east", PLAIN[1])), (1, 0))
        self.assertEqual(learner.paid, 2)
        self.assertFalse(learner.shifts)

    def test_no_payment_no_evidence(self) -> None:
        learner = student()
        word = PLAIN[4]
        key = ("near", "east", word)
        learner.confirmed = dict(zip(PLAIN[:4], range(4)))
        learner.book[key] = Record(np.full(16, 3, dtype=np.int32), learner.hint(key), paid=3)
        decision = learner.offer(*key, (0, 99))
        self.assertFalse(decision.buy)
        self.assertIsNone(learner.expected)
        with self.assertRaises(ValueError):
            learner.settle(True)
        learner.settle(None)
        self.assertFalse(learner.support)
        self.assertFalse(learner.disabled)
        self.assertEqual(learner.paid, 0)
        with self.assertRaises(ValueError):
            learner.settle(None)

    def test_table_cannot_read_count_features(self) -> None:
        learner = student("table")
        self.assertEqual(learner.features, {})
        self.assertEqual(learner.components(("near", "east", PLAIN[5])), (None, 0))
        learner.shifts[PLAIN[5]] = 3
        self.assertEqual(learner.components(("near", "east", PLAIN[5])), (3, 0))

    def test_teacher_law_and_exam_scores_are_evaluator_only(self) -> None:
        batches, order, law = permute(18502, "affine", PLAIN)
        features = dict(zip(PLAIN, range(8)))
        outputs = []
        for teacher, score in ((law, 1.), ((0, 0), 0.)):
            learner = Check(lambda _: SimpleNamespace(logit=0.), features, "checked")
            panel = SimpleNamespace(rate=lambda *_: score)
            outputs.append(run(18502, "affine", "oracle", features, {}, panel,
                               pupil=learner, schedule=(batches, order, teacher)))
        before, after = outputs
        self.assertNotEqual(before["joint_entry"], after["joint_entry"])
        self.assertEqual(before["trace"], after["trace"])
        self.assertEqual(before["paid"], after["paid"])
        self.assertEqual(len(before["games"]), 48)
        self.assertEqual(before["formula_at_entry"], after["formula_at_entry"])


class CountPromptTests(unittest.TestCase):
    def test_only_phrase_and_fixed_prompt_enter_model(self) -> None:
        class Batch(dict):
            def to(self, device):
                return self

            @property
            def attention_mask(self):
                return self["attention_mask"]

        class Tokenizer:
            def __call__(self, prompts, **kwargs):
                self.prompts = prompts
                mask = torch.tensor([[0, 1, 1]] * len(prompts))
                return Batch(input_ids=mask, attention_mask=mask)

            def encode(self, digit, **kwargs):
                return [int(digit)]

            def decode(self, ids):
                return str(ids[0])

        tokenizer = Tokenizer()

        def forward(**kwargs):
            positions = kwargs["position_ids"]
            self.assertEqual(positions.tolist(), [[0, 0, 1]] * 16)
            logits = torch.zeros(16, 3, 10)
            logits[:, -1, 3] = 1.
            logits[:, -1, 9] = 2.
            return SimpleNamespace(last_hidden_state=logits)

        model = SimpleNamespace(model=forward, device="cpu", lm_head=lambda last: last)
        output = Mock()
        with patch.object(count, "load_frozen", return_value=(model, tokenizer)), \
                patch.object(count, "OUT", output), patch("builtins.print"):
            count.main()
        data = json.loads(output.write_text.call_args.args[0])
        self.assertEqual(tokenizer.prompts, [count.ASK + s + " = " for s in sorted(PLAIN + PRESSURE)])
        self.assertEqual(set(data["values"].values()), {3})
        self.assertEqual(set(data["raw"].values()), {"9"})
        self.assertEqual(len(data["scores"]), 16)


if __name__ == "__main__":
    unittest.main()

