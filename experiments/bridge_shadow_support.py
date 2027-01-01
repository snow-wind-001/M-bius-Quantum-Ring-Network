"""Post-hoc all-word and unseen-word audits of two locked Go23 shadow policies."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import torch

from experiments import bridge_shadow as experiment
from mqr.studies.go22_ring import View

WORDS = torch.tensor(list(product((-1., 1.), repeat=12)), dtype=torch.double)
VIEWS = [View(WORDS.view(-1, 2, 6), torch.zeros(4096, 2, 6, dtype=torch.long),
              torch.full((4096,), k)) for k in range(4)]
IDS = (WORDS > 0).long() @ (1 << torch.arange(12))


def pair_map(mask: torch.Tensor, axis: int) -> torch.Tensor:
    """True exactly when both endpoints of a pair satisfy mask."""
    return mask.reshape((2,) * 12).all(axis)


def run(saved: dict) -> dict:
    """Recreate frozen learner paths and verify them against every committed action."""
    torch.set_num_threads(1)
    seed = saved["seed"]
    data, _ = experiment.condition(experiment.study.stream(seed), "balanced")
    stream, split = experiment.disjoint_panels(seed, data["prior"], data["stream"], data["rule"])
    exposed = split["teach"] | split["monitor"]
    unseen = torch.tensor([v not in exposed for v in IDS.tolist()])
    i, j, k, l = data["rule"]
    axes = [(i, j+6)] * 3 + [(k, l+6)]
    target = [WORDS[:, i], WORDS[:, i], -WORDS[:, i], WORDS[:, k]*WORDS[:, l+6]]
    domains = {"full": torch.ones_like(unseen), "unseen": unseen}
    denominators = {key: {axis: pair_map(mask, axis) for axis in (i, j+6, k, l+6)}
                    for key, mask in domains.items()}
    audits = {}
    for mode in ("late", "early"):
        path, receipts = experiment.adapt(data["prior"], stream, mode)
        assert experiment.compact(receipts)["phases"] == saved["runs"][mode]["phases"]
        grades = {key: [] for key in domains}
        cache = {}
        for bank in path:
            if bank not in cache:
                good = [(bank.evaluate(view)[0] > 0) == (y > 0) for view, y in zip(VIEWS, target)]
                score = {}
                for domain, mask in domains.items():
                    score[domain] = {}
                    for name, hit, pair in zip("ABCD", good, axes):
                        pairs = [float(pair_map(hit, axis)[denominators[domain][axis]].double().mean())
                                 for axis in pair]
                        score[domain][name] = dict(accuracy=float(hit[mask].double().mean()),
                                                   both_0=pairs[0], both_1=pairs[1])
                cache[bank] = score
            for name in domains:
                grades[name].append(cache[bank][name])
        audits[mode] = {}
        for domain, rows in grades.items():
            entry = experiment.grade(rows, data["order"])
            entry["first_phase"] = {key: rows[4*data["order"].index(key)+4][key] for key in "CD"}
            audits[mode][domain] = entry
    return dict(seed=seed, unseen=int(unseen.sum()),
                unseen_pairs={str(axis): int(y.sum()) for axis, y in denominators["unseen"].items()},
                runs=audits)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required for matching recorded paths")
    records = json.loads(experiment.OUTPUT.read_text())["records"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run, records))
    summary = {}
    for mode in ("late", "early"):
        summary[mode] = {}
        for domain in ("full", "unseen"):
            rows = [r["runs"][mode][domain] for r in results]
            summary[mode][domain] = dict(joint=sum(r["joint"] for r in rows),
                                         minimum_old=min(r["old"] for r in rows),
                                         minimum_accuracy=min(q["accuracy"] for r in rows
                                                              for q in r["first_phase"].values()))
    report = dict(summary=summary, unseen=sum(r["unseen"] for r in results),
                  min_pairs=min(min(r["unseen_pairs"].values()) for r in results), records=results)
    target = experiment.OUTPUT.with_name("bridge_shadow_support.json")
    target.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    print(summary, report["unseen"], report["min_pairs"])
