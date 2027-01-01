"""E9 receipt-only checks and rejection of isolated archival inconsistencies."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import gzip
import json
import unittest

import numpy as np

from analysis.weave_audit import (
    MATCHED, MODES, RESULTS, audit, audit_seed, check_rules, check_source,
    course, prior, regrade, request, unpack,
)


def first_seed() -> dict:
    """Read one archived student without decompressing the entire cohort."""
    with gzip.open(RESULTS / "weave_main.json.gz", "rt") as stream:
        data = stream.read(1 << 20).lstrip()
        if not data.startswith("["):
            raise ValueError("Expected an archived list")
        while True:
            try:
                return json.JSONDecoder().raw_decode(data[1:].lstrip())[0]
            except json.JSONDecodeError:
                more = stream.read(1 << 20)
                if not more:
                    raise
                data += more


class WeaveAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seed = first_seed()
        cls.data = course(cls.seed)
        cls.lesson = next(a for a in cls.seed["results"] if a["mode"] == "fixed")["lessons"][0]

    def test_regrade_real_seed_without_student_or_environment(self) -> None:
        totals = {mode: Counter() for mode in MODES}
        rows, meta = audit_seed(self.seed, totals)
        self.assertEqual(meta["layouts"], 832)
        for mode in MODES:
            counts = totals[mode]
            self.assertEqual(counts["two_decision_rows"], 32 * 6 * 16)
            self.assertEqual(counts["validation_paid"], 32 * 8)
            self.assertEqual(counts["panels_regraded"], 320)
            self.assertEqual(counts["qualified"], sum(r["qualified"] for r in rows[mode]))
            self.assertEqual(counts["paid"], sum(r["paid"] for r in rows[mode]))
            if mode in MATCHED:
                self.assertEqual(counts["paid"], 1024)
                for row in rows[mode]:
                    self.assertEqual(row["curve_0"], .5)
                    self.assertGreater(row["unbought_rows8"], 0)
                    self.assertLessEqual(row["wait80"], row["wait90"])
                    self.assertEqual(row["qualified"], int(row["added"] and
                                     min(row["end_T"], row["end_P"]) >= .9))

    def test_reject_inverted_duplicate_or_forbidden_pair(self) -> None:
        tables = deepcopy(self.seed["tables"])
        tables[31] = [-v for v in tables[0]]
        with self.assertRaisesRegex(ValueError, "Duplicate rule"):
            check_rules(dict(self.seed, tables=tables))
        pairs = np.arange(16).reshape(8, 2).tolist()
        with self.assertRaisesRegex(ValueError, "one-bit edge"):
            check_rules(dict(self.seed, pairs=pairs))
        with self.assertRaisesRegex(ValueError, "name"):
            check_rules(dict(self.seed, names=[0]*32))

    def test_reject_reused_layout_mislabeled_exam_or_wrong_source(self) -> None:
        rows = [list(batch) for batch in self.seed["prefixes"]]
        rows[2][0] = self.seed["process_prefixes"][:16]
        with self.assertRaisesRegex(ValueError, "Repeated layout"):
            course(dict(self.seed, prefixes=rows))
        with self.assertRaisesRegex(ValueError, "disagree with prefixes"):
            course(dict(self.seed, final=[0]*128))
        with self.assertRaisesRegex(ValueError, "Source student"):
            check_source(dict(self.seed, source=8149))
        with self.assertRaisesRegex(ValueError, "Unexpected formal seed"):
            audit(gzip.compress(b"[]"))

    def test_reject_bad_payments_predictions_validation_and_publication(self) -> None:
        def grade(row: dict) -> dict:
            return regrade(self.seed, self.data, "fixed", 0, row, [], Counter())

        self.assertEqual(grade(self.lesson)["added"], 1)
        for key, row_index in (("a", 0), ("branch", 0), ("y", 0), ("y", 5), ("output", 5)):
            row = deepcopy(self.lesson)
            data = row["trace"][row_index][key]
            data[0] = (1-data[0]) if key == "branch" else (-data[0] or 1)
            with self.subTest(field=key, window=row_index), self.assertRaises(ValueError):
                grade(row)
        for key in ("hits", "paid", "errors"):
            row = deepcopy(self.lesson)
            row["decision"][key] += 1
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "Decision accounting"):
                grade(row)
        row = deepcopy(self.lesson)
        row["trace"][5]["step"] = .25
        with self.assertRaisesRegex(ValueError, "Update size"):
            grade(row)
        for key, index in (("curve", 2), ("end", 0), ("end", 1)):
            row = deepcopy(self.lesson)
            row[key][index] = bytes(x ^ 255 for x in bytes.fromhex(row[key][index])).hex()
            with self.subTest(panel=key, index=index), self.assertRaises(ValueError):
                grade(row)
        row = deepcopy(self.lesson)
        row["release"] = row["curve"][0]
        with self.assertRaisesRegex(ValueError, "Registered process"):
            grade(row)

    def test_packed_order_and_restricted_payment(self) -> None:
        panel = unpack("80" + "00"*14 + "01")
        np.testing.assert_array_equal(np.flatnonzero(panel == 1), [0, 127])
        for text in ("AA"*15, "ZZ"*16, "  "*16):
            with self.assertRaises(ValueError):
                unpack(text)
        rng = np.random.default_rng(9981)
        order = rng.permutation(16)
        ids = np.arange(16)
        counts = np.ones(16, dtype=int)
        precision = np.eye(16)
        self.assertFalse(request(order, ids, counts, precision, False, 3).any())
        fixed = request(order, ids, counts, precision, True, 3)
        np.testing.assert_array_equal(np.flatnonzero(fixed), np.sort(order[:4]))
        for i in (4, 5):
            np.testing.assert_array_equal(request(order, ids, counts, precision, False, i),
                                          order < 8)

    def test_zero_votes_abstain_and_old_clashes_remove_edges(self) -> None:
        votes = np.zeros((13, 16), dtype=int)
        votes[:, :2] = 1
        metric, edges = prior(votes, "fixed", 8)
        self.assertGreater(edges[0, 1], .8)
        self.assertEqual(np.count_nonzero(edges), 2)
        self.assertTrue(np.linalg.eigvalsh(metric).min() > 0)
        votes[8:, 1] = -1
        updated, edges = prior(votes, "fixed", 8)
        self.assertFalse(edges.any())
        np.testing.assert_array_equal(updated, np.eye(16))


if __name__ == "__main__":
    unittest.main()
