"""E1a. Generate fresh, paired history runs under analysis/readout_go_plan.md."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from experiments import go23_expansion as study
from experiments import go24_review as review

OUT = Path("analysis/results/readout_go")
PLAN = Path("analysis/readout_go_plan.md")
SEEDS = tuple(range(33001, 33064, 2))
ARMS = ("combined", "shared_isolated", "fixed")
MODES = ("complete", "within", "balanced")


def within_indices(seed: int, key: int) -> list[list[int]]:
    """Permute [4,16] teaching rows, preserving the last window archive as a set."""
    rng = random.Random(f"readout-within/{seed}/{key}")
    order = [rng.sample(range(i, i + 16), 16) for i in (0, 16, 32)]
    order.append(rng.sample(range(48, 56), 8) + rng.sample(range(56, 64), 8))
    return order


def condition(source: dict, mode: str) -> tuple[dict, dict]:
    """Reassign both first lessons, preserving every other phase and monitor."""
    if mode not in MODES:
        raise ValueError(mode)
    phases = source["stream"].copy()
    schedule = {}
    for k, key in enumerate("CD", 2):
        phase = source["order"].index(key)
        windows = phases[phase]["windows"]
        if mode == "balanced":
            rows, info = review.balanced(windows, source["seed"], k)
            indices = info["row_indices"]
        else:
            indices = [list(range(i, i + 16)) for i in range(0, 64, 16)]
            rows = windows
            if mode == "within":
                indices = within_indices(source["seed"], k)
                batch = study.Lesson.join(windows)
                rows = [batch.select(win) for win in indices]
                assert sorted(indices[-1][:8]) == list(range(48, 56))
        assert sorted(sum(indices, [])) == list(range(64))
        assert all(len({i // 4 for i in win}) == (16 if mode == "balanced" else 4)
                   for win in indices)
        schedule[key] = indices
        phases[phase] = dict(phases[phase], windows=rows)
    data = dict(source, stream=phases)
    for counts in review.composition(data).values():
        assert all(cell == dict(cells=[4] * 4, positive=8) for cell in counts)
    return data, schedule


def run(seed: int) -> int:
    """Fit three original policies per schedule and the optional D-only replay."""
    torch.set_num_threads(1)
    data = study.stream(seed)
    result = dict(seed=seed, order=data["order"], rule=data["rule"],
                  layouts=data["checked_layouts"], schedules={}, runs={},
                  plan=hashlib.sha256(PLAN.read_bytes()).hexdigest())
    for mode in MODES:
        variant, result["schedules"][mode] = condition(data, mode)
        fitted = {name: study.fit(name, variant) for name in ARMS}
        result["runs"][mode] = fitted
        if mode == "balanced":
            alternative, eligibility = review.intervene(variant, fitted["combined"])
            result.update(alternative=alternative, eligibility=eligibility)
    blob = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    path = OUT / f"{seed}.json.gz"
    with path.open("xb") as file:
        file.write(gzip.compress(blob, mtime=0, compresslevel=5))
    return seed


def main() -> None:
    """Save one compressed audit file per paired stream. Existing runs are preserved."""
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the physical history checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2, 3))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    assert set(SEEDS).isdisjoint(study.SEEDS)
    remaining = [seed for seed in SEEDS if not (OUT / f"{seed}.json.gz").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed in pool.map(run, remaining):
            print(f"Wrote {seed}", flush=True)


if __name__ == "__main__":
    main()
