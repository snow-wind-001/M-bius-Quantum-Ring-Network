"""Compare the floating rotation with its exact integer difference coordinates."""
from __future__ import annotations

import json

import numpy as np

from experiments.readout_capacity import OUT, SEEDS, TIE, Bank, lessons, ring, run_bank, words


def canonical(n: int, d: int = 6) -> np.ndarray:
    """Return the d by n signed selection/difference map, valid for d <= n <= 2d."""
    if not d <= n <= 2*d:
        raise ValueError("At most two visits per coordinate")
    r = n - d
    m = np.eye(n, dtype=np.int64)[r:].copy()
    if r:
        m[-r:, :r] = -np.eye(r, dtype=np.int64)
    return m


def audit(n: int, original: dict) -> dict:
    """Check all archived checkpoints and compare the two learners on the same rows."""
    w = words(n)
    a, b = ring(n), canonical(n)
    result = {"floating_unique": len(np.unique(w @ a.T, axis=0)),
              "canonical_unique": len(np.unique(w.astype(np.int64) @ b.T, axis=0)),
              "checkpoints": 0, "online_decisions": 0, "end_decisions": 0,
              "changed_counts": 0, "changed_online": 0, "changed_end": 0}
    for seed in SEEDS:
        ids, q, orders = lessons(seed, n)
        for order, permutation in orders.items():
            old = original[seed][f"{n}/base/{order}"]
            u, v = Bank(a), Bank(b)
            x, y = ids[permutation], q[permutation]
            numeric, ans = run_bank(u, x, y)
            integer, check = run_bank(v, x, y)
            for r, s, t in zip(old["trace"], numeric["trace"], integer["trace"], strict=True):
                keys = ("word", "first", "worst", "mean", "correct", "unseen", "unseen_correct")
                assert all(r[k] == s[k] for k in keys)
                result["changed_counts"] += int(any(s[k] != t[k] for k in keys))
                result["checkpoints"] += 1
            result["changed_online"] += int((ans != check).sum())
            result["online_decisions"] += len(ans)
            ux, vx = u.design(w) @ u.beta.T, v.design(w) @ v.beta.T
            result["changed_end"] += int(((ux > TIE) != (vx > TIE)).sum())
            result["end_decisions"] += ux.size
    return result


if __name__ == "__main__":
    archived = {row["seed"]: row["runs"] for row in json.loads(OUT.read_text())["seeds"]}
    report = {str(n): audit(n, archived) for n in (7, 12)}
    print(report)
    OUT.with_name("readout_precision.json").write_text(json.dumps(report, indent=2) + "\n")
