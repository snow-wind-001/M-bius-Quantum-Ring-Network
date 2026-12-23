"""Third, separate cohort: can a sign change avoid unnecessary expansion?"""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.go22_followup import aggregate, diff_pp, score
from experiments.go22_functions import CACHE, LINK, OUT, prepare, run_arena, save, train
from experiments.go22_interference import flip_control

SEEDS = tuple(range(10401, 10432, 2))
ARMS = ("expand", "sign", "combined")
DEST = OUT.parent / "go22_polarity"


def run(seed: int) -> int:
    torch.set_num_threads(1)
    for study in ("opposite", "hybrid"):
        reverse = study == "opposite"
        data = prepare(seed, reverse=reverse, hybrid=not reverse)
        save(DEST / f"{study}-input-{seed}.json",
             {k: data[k] for k in ("seed", "order", "starts", "teach", "layouts", "reverse", "hybrid")})
        for name in ARMS:
            stats, model, bank, past = train(
                "guard" if name == "sign" else "linked", data, angle=math.pi / 4 if reverse else LINK,
                balanced=True, polarity=name != "expand")
            if reverse:
                stats["paired_opposites"] = flip_control(model, data["sealed"])
            stats.update(study=study, variant=name, angle=model.link_angle, polarity=model.polarity)
            path = f"{study}-{name}-{seed}"
            saved = (model, bank, past)
            save(CACHE / "polarity" / f"{path}.pt", saved)
            scores = {m: run_arena(saved, data, m == "live") for m in ("live", "frozen")}
            save(DEST / f"{path}.json", dict(train=stats, **scores))
            print(path, model.polarity, model.routes, flush=True)
    return seed


def summarize() -> dict:
    result = {}
    for study in ("opposite", "hybrid"):
        rows = {name: [score(study, name, s, dest=DEST) for s in SEEDS] for name in ARMS}
        stats = {name: aggregate(r) for name, r in rows.items()}
        contrasts = {name: {k: diff_pp([a[k] - b[k] for a,b in zip(rows["combined"], rows[name])])
                            for k in ("old_worst", "retained", "joint", "prequential", "final_new")}
                     for name in ("expand", "sign")}
        result[study] = dict(by_arm=stats, combined_minus_control_pp=contrasts, per_seed=rows,
                             games=len(ARMS)*32*len(SEEDS),
                             plies=sum(r[m]["plies"] for r in stats.values() for m in ("live","frozen")))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, SEEDS))
    save(OUT.parent / "go22_polarity.json", summarize())
