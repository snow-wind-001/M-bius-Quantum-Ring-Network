"""Exploratory E1a diagnostic of raw signed feature correlations before fitting."""

from __future__ import annotations

import json
import math
from statistics import mean

import torch

from experiments import readout_go as trial
from mqr.studies.go22_ring import interactions

THRESHOLD = 0.32 * math.cos(math.pi / 12)


def correlate(signs: torch.Tensor, y: torch.Tensor, a: int, b: int) -> dict:
    """Measure raw c = Phi.T @ y / 16 on [16,2,6] signs, excluding target x_a*y_b."""
    assert signs.shape == (16, 2, 6) and y.shape == (16,)
    c = interactions(signs).T @ y / 16
    target = 12 + 6 * a + b
    assert c[target] == 1
    nuisance = c[torch.arange(len(c)) != target]
    return dict(c=c.tolist(), target=target, energy=float(nuisance.square().sum()),
                count=int((nuisance.abs() > THRESHOLD).sum()))


def first_d(raw: dict) -> dict:
    """Regenerate the four teaching windows and verify layout IDs and exposed labels."""
    seed = raw["seed"]
    phase = raw["order"].index("D")
    a, b = raw["rule"][2:]
    targets = ((0, b), (1, a))  # D swaps physical addresses.
    # The generator draws 16 prior batches and 8 per phase, in 8 and 16 row units.
    counter = 16 + 8 * phase
    start = 32 + 32 * phase
    moves = torch.cat([trial.study.make_batch(1000 * seed + counter + t, 16, targets=targets)
                       for t in range(1, 5)])
    layouts = trial.study.verify(moves, targets, sealed=False)["layouts"]
    assert layouts == raw["layouts"][start:start + 16]
    signs = trial.study.observe(moves, torch.full((64,), 3)).signs
    result = {}
    for mode in trial.MODES:
        rows = raw["schedules"][mode]["D"][0]
        x = signs[rows]
        labels = x[:, 0, a] * x[:, 1, b]
        for arm in trial.ARMS:
            decision = raw["runs"][mode][arm]["decisions"][4 * phase]
            assert decision["labels"] == (labels > 0).int().tolist()
        result[mode] = correlate(x, labels, a, b)
    assert result["complete"] == result["within"]
    return dict(seed=seed, order=raw["order"], **result)


def main() -> None:
    """Write c and off-target statistics for each frozen stream and schedule."""
    torch.set_num_threads(1)
    rows = [first_d(trial.review.load_run(trial.OUT, seed)) for seed in trial.SEEDS]
    means = {mode: {key: mean(r[mode][key] for r in rows) for key in ("energy", "count")}
             for mode in trial.MODES}
    output = dict(threshold=THRESHOLD, means=means, streams=rows)
    path = trial.OUT.with_name("readout_go_correlations.json")
    path.write_text(json.dumps(output, allow_nan=False, separators=(",", ":")) + "\n")
    print(means)


if __name__ == "__main__":
    main()
