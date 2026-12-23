"""Matched post-hoc ablations on the third cohort's hybrid task only."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.go22_followup import aggregate, diff_pp, score
from experiments.go22_functions import CACHE, OUT, prepare, run_arena, save, train
from experiments.go22_polarity import DEST, SEEDS

CONDITIONS = ("shared", "isolated")


def run(seed: int) -> int:
    torch.set_num_threads(1)
    data = prepare(seed, hybrid=True)
    published = json.loads((DEST / f"hybrid-input-{seed}.json").read_text())
    assert data["layouts"] == published["layouts"]
    for name in CONDITIONS:
        stats, model, bank, past = train("linked" if name == "shared" else "dynamic", data,
                                         balanced=True, polarity=True, shared_memory=name == "shared")
        stats.update(study="hybrid", variant=name, shared_memory=model.shared_memory, polarity=model.polarity)
        saved = (model, bank, past)
        path = f"hybrid-{name}-{seed}"
        save(CACHE / "polarity" / f"{path}.pt", saved)
        scores = {m: run_arena(saved, data, m == "live") for m in ("live", "frozen")}
        save(DEST / f"{path}.json", dict(train=stats, **scores))
    return seed


def summarize() -> dict:
    rows = {k: [score("hybrid", k, s, dest=DEST) for s in SEEDS] for k in ("combined", *CONDITIONS)}
    stats = {name: aggregate(r) for name, r in rows.items()}
    contrasts = {name: {k: diff_pp([a[k] - b[k] for a,b in zip(rows["combined"], rows[name])])
                        for k in ("old_worst", "retained", "joint", "prequential", "final_new")}
                 for name in CONDITIONS}
    return dict(by_arm=stats, combined_minus_control_pp=contrasts, per_seed=rows,
                additional_games=32*len(SEEDS)*len(CONDITIONS),
                additional_plies=sum(stats[k][m]["plies"] for k in CONDITIONS for m in ("live","frozen")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(max_workers=parser.parse_args().workers) as pool:
        list(pool.map(run, SEEDS))
    save(OUT.parent / "go22_shared.json", summarize())
