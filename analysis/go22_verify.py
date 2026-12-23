"""Replay all trained paths with final source; count distinct records, not replays."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.go22_shared import CONDITIONS
from experiments.go22_functions import ARMS, LINK, OUT, SEEDS, prepare, run_arena, save, train
from experiments.go22_interference import DEST as FOLLOW_OUT, FOLLOW, STUDIES
from experiments.go22_polarity import ARMS as SIGN_ARMS, DEST as POLARITY_OUT, SEEDS as LATE


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def check(seed: int) -> tuple:
    torch.set_num_threads(1)
    counts = Counter()
    layouts = set()
    if seed in SEEDS:
        root, studies = OUT, {"primary": ARMS}
    elif seed in FOLLOW:
        root, studies = FOLLOW_OUT, STUDIES
    else:
        root, studies = POLARITY_OUT, {"opposite": SIGN_ARMS, "hybrid": (*SIGN_ARMS, *CONDITIONS)}
    for study, names in studies.items():
        data = prepare(seed, reverse=study == "opposite", hybrid=study == "hybrid")
        log = read(root / (f"inputs-{seed}.json" if seed in SEEDS else f"{study}-input-{seed}.json"))
        assert all(data[k] == log[k] for k in log)
        layouts.update(log["layouts"])
        for name in names:
            if seed in SEEDS:
                stats = read(root / f"train-{name}-{seed}.json")
                archive = read(root / f"games-{name}-{seed}.json")
            else:
                archive = read(root / f"{study}-{name}-{seed}.json")
                stats = archive["train"]
            replay, model, bank, past = train(
                stats["arm"], data, balanced=seed in LATE or (seed in FOLLOW and name != "original"),
                angle=math.pi / 4 if study == "opposite" else LINK,
                projection=name if name in ("initial","output") else "current",
                polarity=seed in LATE and name != "expand", shared_memory=name == "shared")
            for k, value in replay.items():
                if k != "seconds":
                    assert value == stats[k], (seed, name, study, k)
            counts.update(training_runs=1, windows=len(replay["receipts"]))
            for mode in ("live","frozen"):
                saved = archive[mode]
                g = saved["record"]["games"]
                assert len(g) == 16
                assert all(t["moves"][-2:] == [100,100] for t in g)
                assert saved["summary"]["plies"] == sum(len(t["moves"]) for t in g)
                counts.update(games=len(g), plies=saved["summary"]["plies"], forced=saved["summary"]["forced"])
                if study == "hybrid" and name == "combined":
                    # Replay the full final system from the independently refitted weights.
                    assert run_arena((model, bank, past), data, mode == "live") == saved
                    counts.update(repeated_games=len(g))
    return counts, layouts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    counts = Counter()
    layouts = set()
    with ProcessPoolExecutor(max_workers=parser.parse_args().workers) as pool:
        for record, boards in pool.map(check, (*SEEDS, *FOLLOW, *LATE)):
            counts.update(record)
            assert layouts.isdisjoint(boards)
            layouts.update(boards)
    counts["unique_layouts"] = len(layouts)
    assert counts["games"] == 32 * counts["training_runs"] == counts["windows"]
    save(OUT.parent / "go22_verified.json", counts)
    print(counts)
