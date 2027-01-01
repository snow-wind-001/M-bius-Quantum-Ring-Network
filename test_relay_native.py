"""Offline checks of native reconstruction. No model, GPU or network required."""
import json
import unittest

import numpy as np

from experiments import relay_native as native


class NativeTests(unittest.TestCase):
    def test_delay_partition(self) -> None:
        groups = native.delay_groups()
        self.assertEqual((groups["seen"].sum(), groups["novel"].sum()), (48, 80))
        np.testing.assert_array_equal(groups["seen"] ^ groups["novel"], groups["all"])

    def test_cancel_numerator_without_discarding_query(self) -> None:
        rng = np.random.default_rng(533)
        h, v = rng.normal(size=(12, 40)), rng.normal(size=40)
        s, empty = rng.normal(size=(2, 12))
        result = native.offsets(s, empty, h @ v)
        for key, expected in (("live", h @ v+s), ("no_base", s), ("clear", h @ v+empty)):
            z = h + np.outer(result[key], v/(v @ v))
            np.testing.assert_allclose(z @ v, expected, atol=1e-13, rtol=0)
            np.testing.assert_allclose(z-np.outer(z @ v, v/(v @ v)),
                                       h-np.outer(h @ v, v/(v @ v)), atol=1e-13, rtol=0)

    def test_seed_pairing(self) -> None:
        y = np.tile(np.array([1., -1.])[None, :, None], (32, 1, 16))
        self.assertEqual(native.interval(y), [0., 0., 0.])
        y[::2] += 1.
        self.assertEqual(native.interval(y), [.5, .5, .5])

    def test_archive_counts(self) -> None:
        path = native.OUT/"relay_native.json"
        if not path.exists():
            self.skipTest("Requires offline record")
        r = json.loads(path.read_text())
        self.assertEqual(r["stats"]["action_differences"], 0)
        self.assertEqual(r["streams"], 64)
        self.assertEqual(r["exact_endpoint_cells"], 1536)
        for mode in native.MODES:
            self.assertEqual(r["stats"][mode]["sign_changes"], 0)
            for key in ("forced", "exact", "changed"):
                arr = np.asarray(r["packed"][mode][key]["within_seed_axis_task_family_lag"])
                self.assertEqual(arr.shape, (32, 2, 4, 4, 8))
                for phase, t in enumerate(native.TASKS):
                    for family, f in enumerate(native.FAMILIES):
                        for band, sl in (("all", slice(None)), ("seen", slice(3)),
                                         ("novel", slice(3, None))):
                            cell = r["summary"][mode][band][t][f]
                            actual = arr[:, :, phase, family, sl].sum()
                            self.assertEqual(actual, cell[key+"_count"])
                            self.assertEqual(cell[key], actual/cell["n"])
                            if mode == "clear" and key == "forced":
                                self.assertEqual(cell[key], .5)


if __name__ == "__main__":
    unittest.main()
