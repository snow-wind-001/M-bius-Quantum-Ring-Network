"""Run the preregistered legal-history, growth, and online transfer study on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import copy
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mqr.studies.go17_history import Batch, HELD_GROUPS, HistorySet, SEEDS, TASKS, groups_for, task_order
from mqr.studies.go17_online import Learner, accuracy
from mqr.studies.go17_ring import DIM, ROUTES, Student

OUT, CACHE = ROOT / "analysis/results", ROOT / "checkpoints/go17"


def save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def restore(path: Path):
    return torch.load(path, weights_only=False, map_location="cpu")


def prepare(seed: int) -> None:
    factory = HistorySet(seed + 3331)
    groups = [g for t in TASKS for g in groups_for(t)]
    seen = [g for g in groups if g not in HELD_GROUPS]
    mechanism = [factory.sample(16, seen, "mechanism_train") for _ in range(128)]
    hold = factory.sample(128, sorted(HELD_GROUPS), "mechanism_held")
    source = factory.sample(128, seen, "mechanism_source")
    test = {name: factory.sample(32, groups_for(name), "stream_test") for name in TASKS}
    stream = [
        [factory.sample(8, groups_for(task), "stream_train") for _ in range(4)] for task in task_order(seed)
    ]
    save(
        CACHE / f"data-{seed}.pt",
        dict(mechanism=mechanism, hold=hold, source=source, test=test, stream=stream, order=task_order(seed)),
    )
    save(
        OUT / f"go17_pairs_{seed}.json",
        dict(
            seed=seed,
            rejected=factory.rejected,
            layouts={name: sorted(values) for name, values in factory.signatures.items()},
        ),
    )


def evaluate(model: Student, test: dict[str, Batch]) -> dict:
    whole = Batch.join(list(test.values()))
    with torch.no_grad():
        scores = model(whole.moves).split([len(b) for b in test.values()])
    return {name: accuracy(s, b.labels) for (name, b), s in zip(test.items(), scores)}


def mechanism(seed: int, data: dict, *, extra: bool = False) -> None:
    records = {}
    for name in ROUTES if extra else ("coupled", "independent"):
        model = Student(seed, name)
        opt = torch.optim.Adam(model.parameters(), lr=0.012)
        for batch in data["mechanism"]:
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(batch.moves), batch.labels.float()).backward()
            opt.step()
        record = dict(resources=model.structural_bytes())
        with torch.no_grad():
            for split in ("source", "hold"):
                batch = data[split]
                regular, cut = model(batch.moves), model(batch.moves, cut=True)
                record[split] = dict(
                    full=accuracy(regular, batch.labels),
                    cut=accuracy(cut, batch.labels),
                    changed=int(((regular > 0) != (cut > 0)).sum()),
                    correct=(regular.gt(0) == batch.labels.bool()).int().tolist(),
                    cut_correct=(cut.gt(0) == batch.labels.bool()).int().tolist(),
                )
            x = data["hold"].moves[:32, 4:5]
            zero = torch.zeros(32, 4, DIM)
            impulse = torch.randn(zero.shape, generator=torch.Generator().manual_seed(seed))
            impulse /= impulse.flatten(1).norm(dim=1)[:, None, None]
            baseline = model(x, initial=(zero, zero), return_state=True)[1]
            gain = []
            for donor in range(2):
                branch = (impulse, zero) if donor == 0 else (zero, impulse)
                state = model(x, initial=branch, return_state=True)[1]
                gain.append(float((state[1 - donor] - baseline[1 - donor]).flatten(1).norm(dim=1).mean()))
            record["cross_gain"] = gain
        x = data["hold"].moves[:8]
        compact, full = model(x), model(x, full_positions=True)
        params = list(model.parameters())
        g1 = torch.autograd.grad(compact.sum(), params)
        g2 = torch.autograd.grad(full.sum(), params)
        record["full_position_logit_error"] = float((compact - full).detach().abs().max())
        record["full_position_gradient_error"] = max(float((a - b).abs().max()) for a, b in zip(g1, g2))
        if record["full_position_logit_error"] > 2e-5 or record["full_position_gradient_error"] > 2e-4:
            raise RuntimeError("Four-site implementation differs from explicit spatial recurrence")
        save(CACHE / f"mechanism-{name}-{seed}.pt", model.state_dict())
        records[name] = record
    study = "routes" if extra else "mechanism"
    save(OUT / f"go17_{study}_{seed}.json", dict(seed=seed, arms=records))


def train_arm(seed: int, arm: str, data: dict, schedule: set[int]) -> dict:
    learner = Learner(seed, arm)
    unrelated = Learner(seed, arm)
    records, stages, fresh, unrelated_curves = [], [], {}, {}
    first_resource = learner.resource()
    for task, windows in zip(data["order"], data["stream"]):
        controls = placebo = None
        if task in "CD" and task not in fresh:
            controls = Learner(seed, arm)
            if learner.model.active == 2 and controls.model.active == 1:
                controls.grow(data["stream"][0][0].moves)
            fresh[task] = [evaluate(controls.model, {task: data["test"][task]})[task]]
            placebo = copy.deepcopy(unrelated)
            if learner.model.active == 2 and placebo.model.active == 1:
                placebo.grow(data["stream"][0][0].moves)
            unrelated_curves[task] = [evaluate(placebo.model, {task: data["test"][task]})[task]]
        curve = [evaluate(learner.model, data["test"])]
        for batch in windows:
            budget = (2 if learner.windows in schedule else 1) if arm == "scheduled" else None
            row = learner.update(batch, cost_active=budget)
            records.append(row)
            curve.append(evaluate(learner.model, data["test"]))
            unrelated.update(Batch(batch.moves, (batch.moves[:, -1] >= 50).byte()), cost_active=budget)
            if controls is not None:
                controls.update(batch, cost_active=budget)
                fresh[task].append(evaluate(controls.model, {task: data["test"][task]})[task])
                placebo.update(batch, cost_active=budget)
                unrelated_curves[task].append(evaluate(placebo.model, {task: data["test"][task]})[task])
        stages.append(dict(task=task, curve=curve))
    save(CACHE / f"{arm}-{seed}.pt", learner)
    weights = b"".join(p.detach().contiguous().numpy().tobytes() for p in learner.model.live_parameters())
    return dict(
        stages=stages,
        windows=records,
        fresh=fresh,
        unrelated=unrelated_curves,
        birth=learner.birth,
        initial_resource=first_resource,
        worker_high_water_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        version=learner.version,
        resources=learner.resource(),
        weight_hash=hashlib.sha256(weights).hexdigest(),
    )


def train(seed: int, data: dict) -> None:
    results = {}
    schedule = set()
    for arm in ("growth", "pool", "scheduled", "single", "coupled", "independent", "gru"):
        results[arm] = train_arm(seed, arm, data, schedule)
        if arm == "growth":
            n = sum(w["train_rings"] == 2 for w in results[arm]["windows"])
            schedule = {j for j in range(32) if (j + 1) * n // 32 > j * n // 32}
    save(OUT / f"go17_stream_{seed}.json", dict(seed=seed, order=data["order"], arms=results))


def run_item(job: tuple[str, int]) -> None:
    stage, seed = job
    torch.set_num_threads(1)
    start = time.perf_counter()
    if stage in ("prepare", "all"):
        prepare(seed)
    if stage in ("mechanism", "routes", "train", "all"):
        data = restore(CACHE / f"data-{seed}.pt")
        if stage in ("mechanism", "all"):
            mechanism(seed, data)
        if stage in ("routes", "all"):
            mechanism(seed, data, extra=True)
        if stage in ("train", "all"):
            train(seed, data)
    if stage in ("games", "all"):
        from mqr.studies.go17_arena import run_arena

        run_arena(seed, CACHE, OUT)
    print(f"{stage} seed={seed} finished in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("prepare", "mechanism", "routes", "train", "games", "all"), default="all"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(args.stage, s) for s in args.seeds]
    if args.workers == 1:
        for job in jobs:
            run_item(job)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run_item, jobs))
