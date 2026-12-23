"""Check the finite score bound on archived cohorts I--III without retraining.

Run python3 old_stairs.py from any directory using the path to this file.
The only input is results/cube_records.json.gz next to this script.
"""
from __future__ import annotations

from collections import Counter
import gzip
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"
SIGNS = np.array(list(product((-1, 1), repeat=6)), dtype=float)
A_TARGET = SIGNS[:, 1, None] > 0
D_TARGET = SIGNS[:, 5, None] * SIGNS[None, :, 0] > 0


def decode(angle: float) -> np.ndarray:
    """Return all 64 six-write states after unit-retention synthesis, shape (64, 6)."""
    # Dot products between shifted and reference write vectors, computed directly
    # from phase differences rather than loading folded scores or their decisions.
    kernel = np.array([
        [sum(math.cos((j - t) * k * math.pi / 6 + (5 - t) * angle)
             for k in (1, 3, 5)) / 3 for j in range(6)]
        for t in range(6)
    ])
    return SIGNS @ kernel


def evaluate(cell: dict) -> tuple[int, int, int, int]:
    """Reconstruct A errors, D pair hits along x6 and y1, and the ceiling in pairs."""
    # Every eligible archived A/D decision uses the same base route. Other routes
    # can exist for B or C, but none enters this score.
    assert cell["routes"][0] == cell["routes"][3] == 0
    x, y = (decode(theta) for theta in cell["theta"][0])
    w = np.array(cell["weights"][0])
    score = (x @ w[:6])[:, None] + (y @ w[6:12])[None, :] + x @ w[12:].reshape(6, 6) @ y.T
    signs = cell["polarity"] or [1] * 4
    a = signs[0] * (score + cell["bias"][0])
    d = signs[3] * (score + cell["bias"][3])
    assert np.abs(a).min() > 1e-12 and np.abs(d).min() > 1e-12
    mistakes = int(((a > 0) != A_TARGET).sum())
    ok = (d > 0) == D_TARGET
    # x6 is the least significant bit of each row index, y1 the most
    # significant bit of each column index. Each axis has 2,048 pairs.
    x_hits = int((ok[::2] & ok[1::2]).sum())
    y_hits = int((ok[:, :32] & ok[:, 32:]).sum())
    assert mistakes == cell["old"]["error"][0] * 4096
    assert [x_hits, y_hits] == [rate * 2048 for rate in cell["D"]["pair"]]
    ceiling = 1024 + 16 * min(64, mistakes // 16)
    assert max(x_hits, y_hits) <= ceiling
    return mistakes, x_hits, y_hits, ceiling


def audit(groups: list[dict]) -> dict:
    """Filter from the task and route metadata alone, then check the archived counts."""
    counts = Counter()
    policies = {}
    trace = []
    for group in groups:
        cohort, study = group["cohort"], group["study"]
        assert study in {"combination", "opposite", "hybrid"}
        for model in group["models"]:
            label = f'{cohort}_{study}_{model["variant"]}'
            by_policy = policies.setdefault(label, Counter())
            assert len(model["cells"]) == 33
            for t, cell in enumerate(model["cells"]):
                if model["arm"] in {"decay", "compensated"}:
                    group_name = "time_dependent"
                elif study == "opposite":
                    group_name = "opposite_D"
                elif cell["routes"][0] != cell["routes"][3]:
                    group_name = "different_routes"
                else:
                    group_name = "eligible"
                counts[group_name] += 1
                by_policy[group_name] += 1
                assert (group_name == "eligible") == (cell.get("D", {}).get("bound") is not None)
                if group_name != "eligible":
                    continue
                errors, a, b, cap = evaluate(cell)
                trace.append([label, model["seed"], t, errors, a, b, cap])
                previous = min(2048, 1024 + errors)
                assert previous == cell["D"]["bound"] * 2048
                by_policy["strictly_tighter"] += int(cap < previous)
                by_policy["equal_axes"] += int(a == cap) + int(b == cap)
                by_policy["equal_both"] += int(a == b == cap)
                by_policy["final_eligible"] += int(t == 32)
    assert sum(counts.values()) == 544 * 33
    assert all(sum(row[k] for k in counts) == 16 * 33 for row in policies.values())
    assert counts["eligible"] == len(trace) == 2656
    interior = [row for row in trace if row[-1] < 2048]
    matches = Counter(e for *_, e, a, b, c in trace if max(a, b) == c)
    return dict(
        population="Uniform 4096 canonical signs at unit retention. A=x2, D=x6*y1.",
        filter_order=["time_dependent", "opposite_D", "different_routes", "eligible"],
        counts=counts, by_policy=dict(sorted(policies.items())),
        by_cohort={i: sum(row["eligible"] for k, row in policies.items() if k.startswith(f"{i}_"))
                   for i in (1, 2, 3)},
        axes_checked=2*len(trace),
        violations=sum(int(a > c) + int(b > c) for *_, a, b, c in trace),
        nonsaturated_snapshots=len(interior),
        nonsaturated_min_gap_pairs=min(c - max(a, b) for *_, a, b, c in interior),
        equality_snapshots_by_A_errors=dict(matches),
        max_tightening_pairs=max(min(2048, 1024 + e) - cap for *_, e, a, b, cap in trace),
        totals={k: sum(row[k] for row in policies.values()) for k in
                ("strictly_tighter", "equal_axes", "equal_both", "final_eligible")},
        columns=["policy", "seed", "checkpoint_0_to_32", "A_errors_of_4096",
                 "D_x6_hits_of_2048", "D_y1_hits_of_2048", "ceiling_of_2048"],
        trace=sorted(trace),
    )


if __name__ == "__main__":
    with gzip.open(RESULTS / "cube_records.json.gz", "rt") as source:
        output = audit(json.load(source))
    with (RESULTS / "old_stairs.json").open("w") as f:
        json.dump(output, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(output["counts"], output["by_cohort"], output["totals"], flush=True)
