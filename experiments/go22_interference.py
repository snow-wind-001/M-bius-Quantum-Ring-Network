"""Fresh, separate tests of path-weighted shrinkage and opposite-action transfer."""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.go22_functions import CACHE, LINK, OUT, prepare, run_arena, save, train
from mqr.studies.go22_ring import View

FOLLOW = tuple(range(10301, 10332, 2))
STUDIES = {
    "combination": ("original", "free", "veto", "current", "adaptive"),
    "opposite": ("free", "veto", "initial", "output", "current", "adaptive"),
}
DEST = OUT.parent / "go22_followup"


def flip_control(model, sealed: list) -> float:
    """Counterfactual high-bit queries over the very same sealed observations."""
    hits = []
    for panel in sealed[:2]:
        v = panel.view
        other = View(v.signs, v.ages, v.keys + 2)
        a = (model.evaluate(v)[0] > 0) == (panel.labels > 0)
        b = (model.evaluate(other)[0] > 0) == (panel.labels < 0)
        hits.append(a & b)
    return float(torch.cat(hits).double().mean())


def run(seed: int) -> int:
    torch.set_num_threads(1)
    for study, arms in STUDIES.items():
        reverse = study == "opposite"
        data = prepare(seed, reverse=reverse)
        save(DEST / f"{study}-input-{seed}.json",
             {k: data[k] for k in ("seed","order","starts","teach","layouts","reverse")})
        for name in arms:
            arm = {"free":"mixed_free", "veto":"mixed_veto", "adaptive":"linked"}.get(name, "mixed")
            projection = name if name in ("initial", "output") else "current"
            stats, model, bank, past = train(arm, data, angle=math.pi / 4 if reverse else LINK,
                                             balanced=name != "original", projection=projection)
            if reverse:
                stats["paired_opposites"] = flip_control(model, data["sealed"])
            stats.update(study=study, variant=name, angle=model.link_angle, balanced=bank.weight_by_link)
            path = f"{study}-{name}-{seed}"
            saved = (model, bank, past)
            save(CACHE / "followup" / f"{path}.pt", saved)
            scores = {m: run_arena(saved, data, m == "live") for m in ("live", "frozen")}
            save(DEST / f"{path}.json", dict(train=stats, **scores))
            print(path, stats["routes"], scores["live"]["summary"]["wins"], flush=True)
    return seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    with ProcessPoolExecutor(max_workers=parser.parse_args().workers) as pool:
        list(pool.map(run, FOLLOW))
