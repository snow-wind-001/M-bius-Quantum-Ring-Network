"""Replay complete student lineages, then score the matched stay/wake/grow alternatives offline."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.go20_verify import measurements, read_json, truth
from experiments.go20_online_rings import CACHE, OUT, initial_learner, prior, restore, save
from mqr.studies.go20_control import online_phase
from mqr.studies.go20_stream import SEEDS, WIDTH, task_order


def audit(job):
    seed, arm = job
    torch.set_num_threads(1)
    data = restore(CACHE / f"stream-{seed}.pt")
    actual = restore(CACHE / f"{arm}-{seed}.pt")
    source = read_json(OUT / f"go20_train_{arm}_{seed}.json")
    start, initial = prior(seed, "local", data)
    learner = initial_learner(seed, arm, start)
    qualified = list(initial["qualified"])
    snapshots = []
    for i, (rows, panels) in enumerate(zip(data["stream"], data["panels"])):
        models = {}
        learner, additions, r = online_phase(
            learner,
            start,
            rows,
            panels,
            adaptive=True,
            eligible=all(qualified[-2:]),
            cost_aware=arm.startswith("angle_economy") or arm == "reuse_first",
            confirm_reuse=arm == "reuse_first",
            audit_models=models,
        )
        match = source["phases"][i]
        for key in ("selected", "bank", "trace", "branches", "dispatch", "issued", "scores", "skipped"):
            assert r[key] == match[key], (seed, arm, i, key)
        for j, model in enumerate(additions, 1):
            saved = actual["stages"][4 * i + j].state_dict()
            assert saved.keys() == model.state_dict().keys()
            assert all(torch.equal(t, saved[k]) for k, t in model.state_dict().items()), (seed, arm, i, j)
        qualified.append(r["old_pass"])
        snapshots.append(models)
    # No official panel has been opened until all publications and replay checks have finished.
    formal = restore(CACHE / f"formal-{seed}.pt")
    result = []
    with torch.inference_mode():
        for i, models in enumerate(snapshots):
            name = task_order(seed)[i]
            details = {}
            for task in "ABCD":
                x = formal[task].reshape(-1, WIDTH)
                y = torch.tensor([truth(row) for row in x.tolist()])
                details[task] = {key: measurements(model(x), y) for key, model in models.items()}
            result.append(dict(task=name, selected=source["phases"][i]["selected"], alternatives=details))
    save(OUT / f"go20_branches_{arm}_{seed}.json", dict(identical_snapshots=32, phases=result))
    print(seed, arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--arms", nargs="+", default=["angle_adaptive", "angle_economy"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(audit, [(s, a) for s in args.seeds for a in args.arms]))
