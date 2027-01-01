"""E19 independent fair-coin admission audit. One fresh cue per student."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np

from experiments.shore_go import ROOT, Expanding, complete, menu, prefix


PLAN = ROOT / "analysis/shore_go_guard_plan.md"
OUT = ROOT / "analysis/results/shore_go_noise.json"


def run(seed: int) -> list:
    agents = [Expanding("grow", verification=k) for k in (6, 12)]
    rng = random.Random(seed + 900003)
    noise = random.Random(seed + 900004)
    for _ in range(40):
        common = prefix(rng)
        pair = tuple(menu(common, rng, 2))
        response = rng.getrandbits(64)
        commitments = []
        for learner in agents:
            learner.start()
            for point in common.move_history:
                learner.observe(point)
            commitments.append(learner.offer("cue", pair))
        truth = noise.randrange(2)
        for learner, offer in zip(agents, commitments):
            complete(common, pair[offer.choice], response)
            learner.settle(offer.choice == truth if offer.buy else None)
    return [[a.paid, int(a.deployed > 8), int(a.ledger["cue"].saved is not None),
             a.cost["resident_slots"], a.cost["shadow_slots"]] for a in agents]


def main() -> None:
    seeds = range(19401, 23497)
    with ProcessPoolExecutor(max_workers=3) as workers:
        rows = list(workers.map(run, seeds, chunksize=8))
    x = np.array(rows)
    diff = x[:, 1] - x[:, 0]
    rng = np.random.default_rng(23497)
    # Batched resampling avoids a (10000,4096,5) temporary.
    averages = np.concatenate([
        diff[rng.integers(len(rows), size=(50, len(rows)))].mean(1) for _ in range(200)
    ])
    result = {"plan": sha256(PLAN.read_bytes()).hexdigest(), "first_seed": seeds.start,
              "fields": ["paid", "promote", "seal", "slots", "shadow_slots"],
              "thresholds": [6, 12], "sum": x.sum(0).tolist(), "games": 2*40*len(rows),
              "paired_delta": diff.mean(0).tolist(),
              "interval": np.quantile(averages, [.025, .975], axis=0).tolist(), "rows": rows}
    OUT.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(result["sum"], result["interval"])


if __name__ == "__main__":
    main()

