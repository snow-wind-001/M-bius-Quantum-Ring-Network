"""Integer checks for shared thresholds on the uniform twelve-sign cube.

Run with Python 3.10+ from any directory. Enumeration checks attainability.
The accompanying proof gives the universal upper bound.
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path


OUT = Path(__file__).resolve().parent / "results" / "staircase.json"
Word = tuple[int, ...]
SIGNS = (-1, 1)
M = 64
WORDS = tuple(product(SIGNS, repeat=12))
PAIRS = len(WORDS) // 2
AXES = (5, 6)  # x6, y1 in a concatenated zero-based word


def oriented_hit(score: int, threshold: int, orientation: int, target: int) -> bool:
    """Check an oriented target with ties assigned to the raw negative class."""
    raw = 1 if orientation * (score - threshold) > 0 else -1
    return orientation * raw == target


def check_orders() -> int:
    """Four ranks suffice for all weak orders of two scores and two thresholds."""
    count = 0
    for u, v, ta, td in product(range(4), repeat=4):
        for pa, pd in product(SIGNS, repeat=2):
            both_a = oriented_hit(u, ta, pa, 1) and oriented_hit(v, ta, pa, -1)
            both_d = oriented_hit(u, td, pd, -1) and oriented_hit(v, td, pd, 1)
            assert not both_a or u > v
            assert not both_d or v > u
            count += 1
    return count


def features(word: Word) -> Word:
    """Return 12 singleton and 36 row-major cross-region coordinates."""
    return word + tuple(a * b for a in word[:6] for b in word[6:])


def witness(k: int) -> tuple[list[int], int]:
    """Coefficients and constant of the integer score, for 0 <= k <= 64."""
    weights = [0] * 48
    weights[1] = 3 * M - 2 * k
    weights[12 + 5 * 6] = 2 * M
    for j in range(6):
        weights[6 + j] = weights[12 + 6 + j] = 2**j
    return weights, M - 1 - 2 * k


def counts(scores: dict[Word, int]) -> dict[str, int]:
    """Compare both endpoints of each edge exactly once for each query axis."""
    errors_a = sum((s > 0) != (w[1] > 0) for w, s in scores.items())
    correct_d = {w for w, s in scores.items() if (s > -2) == (w[5] == w[6])}
    hits = []
    for axis in AXES:
        hits.append(sum(w[:axis] + (1,) + w[axis + 1:] in correct_d
                        for w in correct_d if w[axis] == -1))
    return dict(a_errors=errors_a, d_x6_pairs=hits[0], d_y1_pairs=hits[1])


def verify() -> dict:
    """Verify each error-budget step and one score outside the affine class."""
    orders = check_orders()
    design = {w: features(w) for w in WORDS}
    frontier = []
    for k in range(M + 1):
        weights, bias = witness(k)
        scores = {}
        for w, row in design.items():
            score = bias + sum(v * b for v, b in zip(row, weights, strict=True))
            index = sum(2**j for j, bit in enumerate(w[6:]) if bit > 0)
            t = index - k
            assert score == (2*M + 1 + 2*t) * w[1] + 2*M * w[5] * w[6] + 2*t
            assert score not in (0, -2)
            scores[w] = score
        observed = counts(scores)
        assert observed["a_errors"] == 16 * k
        assert observed["d_x6_pairs"] == observed["d_y1_pairs"] == 1024 + 16 * k
        frontier.append(dict(k=k, **observed))
        if k == 0:
            # Change only one (+,-) endpoint. No affine slice can do this.
            scores[(1,) * 5 + (-1,) + (1,) * 6] = -3
            example = counts(scores)
            assert example == dict(a_errors=1, d_x6_pairs=1025, d_y1_pairs=1025)

    keep_a = max(r["k"] for r in frontier if 20*r["a_errors"] <= len(WORDS))
    pass_d = min(r["k"] for r in frontier if 5*r["d_x6_pairs"] >= 4*PAIRS)
    assert (keep_a, pass_d) == (12, 39)
    return dict(word_count=len(WORDS), pairs_per_axis=PAIRS, rank_assignments=orders,
                last_k_with_A_at_least_95pct=keep_a, first_k_with_D_at_least_80pct=pass_d,
                non_affine_counterexample=example, frontier=frontier)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this check.")
    result = verify()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Verified 65 steps on both axes and a non-affine counterexample.")
