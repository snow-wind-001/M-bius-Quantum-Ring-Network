"""Read back every E8 body independently of its generator and check its semantics."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations, permutations, product
import re
import unittest

import numpy as np

from mqr.studies.factor_language import FAMILIES, OPS, bodies
from mqr.studies.relay_language import lexemes


# Parse the visible operands, not the internal renderer data or cache indices.
_PATTERNS = {
    "T": r"(Black|White) first played in the (upper|right) half\.",
    "P": r"the (top five rows|five rightmost columns) for (Black|White)'s very first stone\.",
    "H": r"(Black|White)'s opening move was in one of the (rows 6 through 10|columns F, G, H, J and K)\.",
    "G": r"whether (Black|White)'s first placement was (above the horizontal midline|to the right of the vertical midline)",
    "V": r"(Black|White) did not place its first stone in the (upper|right) half\.",
}
_UPPER = {"upper", "top five rows", "rows 6 through 10", "above the horizontal midline"}


def read_operands(family: str, body: str) -> tuple[int, ...]:
    slots = []
    for pair in re.findall(_PATTERNS[family], body):
        color, location = pair[::-1] if family == "P" else pair
        slots.append(int(color == "White")+2*int(location not in _UPPER))
    return tuple(slots)


def read_logic(family: str, body: str, a: bool, b: bool) -> bool:
    """Interpret the English question independently of the requested mask."""
    if family == "V":
        a, b = not a, not b
    n = int(a)+int(b)
    endings = {
        "T": {"Are the descriptions either both accurate or both inaccurate?": a == b,
              "Is exactly one description accurate?": n == 1,
              "Is each description accurate?": a and b,
              "Is at least one description accurate?": n >= 1},
        "P": {"Do the two searches succeed together or fail together?": (a and b) or not (a or b),
              "Does one search succeed while the other fails?": a != b,
              "Do the two searches both succeed?": a and b,
              "Does at least one search succeed, including when both do?": a or b},
        "H": {"Is the count even?": n % 2 == 0,
              "Is the count odd?": n % 2 == 1,
              "Does the count reach two?": n >= 2,
              "Is the count greater than zero?": n > 0},
        "G": {"would your answers match?": a == b,
              "would you give opposite answers?": a != b,
              "would you answer affirmatively in both instances?": a and b,
              "would you answer affirmatively in one or both instances?": a or b},
        "V": {"Do the statements match in truth value?": a == b,
              "Is one statement true and the other false?": a != b,
              "Are both statements false?": not a and not b,
              "Is at least one statement false?": not a or not b},
    }
    head, question = body.rsplit(", " if family == "G" else ". ", 1)
    if not head:
        raise ValueError("Missing predicate text")
    return endings[family][question]


class FactorLanguageTests(unittest.TestCase):
    def test_all_pair_orders_and_truth_tables(self) -> None:
        self.assertEqual(FAMILIES, ("T", "P", "H", "G", "V"))
        self.assertEqual(OPS, (9, 6, 8, 14))
        for family, (i, j), op in product(FAMILIES, permutations(range(4), 2), OPS):
            body = bodies(family, i, j, op)
            first, second = read_operands(family, body)
            self.assertEqual((first, second), (j, i) if family == "G" else (i, j))
            for bits in product((False, True), repeat=4):
                expected = (op >> (2*bits[i]+bits[j])) & 1
                self.assertEqual(read_logic(family, body, bits[first], bits[second]), bool(expected))

    def test_complete_corpus_is_unique_and_deterministic(self) -> None:
        texts = set()
        sequences = set()
        for family, (i, j), op in product(FAMILIES, permutations(range(4), 2), OPS):
            body = bodies(family, i, j, op)
            self.assertEqual(body, bodies(family, np.int64(i), np.int64(j), np.int64(op)))
            self.assertRegex(body, r"^[A-Z][a-zA-Z0-9 ,'.]*\?$")
            self.assertNotIn("  ", body)
            self.assertNotRegex(body, r"\b(?:T|P|H|G|V|slot|mask|task|Answer|ID)\b(?!,)")
            self.assertNotRegex(body.replace("6 through 10", ""), r"\d")
            texts.add(body)
            sequences.add(tuple(lexemes(body)))
        self.assertEqual(len(texts), 240)
        self.assertEqual(len(sequences), 240)

    def test_canonical_word_bags_expose_only_the_crossed_binding_ambiguity(self) -> None:
        bags = defaultdict(list)
        for family, (i, j), op in product(FAMILIES, combinations(range(4), 2), OPS):
            key = tuple(sorted(lexemes(bodies(family, i, j, op))))
            bags[key].append((family, i, j, op))
        self.assertEqual(len(bags), 100)
        collisions = {tuple(records) for records in bags.values() if len(records) > 1}
        expected = {((f, 0, 3, op), (f, 1, 2, op)) for f in FAMILIES for op in OPS}
        self.assertEqual(collisions, expected)
        # A perfect history representation cannot disambiguate the same word bag
        # when the two requests are equally likely and show the same four bits.
        for family in FAMILIES:
            errors = 0
            for records in bags.values():
                if len(records) < 2 or records[0][0] != family:
                    continue
                for bits in product((False, True), repeat=4):
                    labels = [(op >> (2*bits[i]+bits[j])) & 1 for _, i, j, op in records]
                    errors += int(labels[0] != labels[1])
            self.assertEqual(errors, 28)

    def test_no_full_body_reused_from_e7(self) -> None:
        from experiments.compose_language import FAMILIES as legacy_families
        from experiments.compose_language import PREFIX, SUFFIX, questions

        previous = {q[len(PREFIX):-len(SUFFIX)] for f in legacy_families for q in questions(f)}
        self.assertEqual(len(previous), 160)
        for family, (i, j), op in product(FAMILIES, permutations(range(4), 2), OPS):
            self.assertNotIn(bodies(family, i, j, op), previous)

    def test_reject_invalid_input_without_defaulting_to_another_task(self) -> None:
        for family in ("", "t", "T0", None, 1, ["P"]):
            with self.assertRaises(ValueError):
                bodies(family, 0, 1, 9)
        for i, j, op in ((1, 1, 9), (-1, 2, 6), (1, 4, 8), (0, 1, 7), (True, 2, 8),
                         (0, 1., 6), (0, 1, 14.), (0, 1, "9"), (None, 1, 9)):
            with self.assertRaises(ValueError):
                bodies("H", i, j, op)


if __name__ == "__main__":
    unittest.main()
