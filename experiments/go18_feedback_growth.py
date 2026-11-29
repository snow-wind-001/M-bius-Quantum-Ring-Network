"""Run independent-cue teaching, prospective feasible-growth trials and complete Go matches."""

from __future__ import annotations

import argparse
import copy
import hashlib
import resource
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.go17_growth import restore, save
from mqr.studies.go17_arena import play_series
from mqr.studies.go18_growth import (
    FixedFloorsLearner,
    GrowthTrial,
    bank_id,
    check_floors,
    learn_prior,
    monitor,
    predict,
    snapshot,
)
from mqr.studies.go18_teaching import SEEDS, choose_lessons, compatible_rules, make_data, reveal, teachable


CACHE, OUT = ROOT / "checkpoints/go18", ROOT / "analysis/results"
ARMS = {
    "diagonal_one": ("diagonal", "one"),
    "random_one": ("random", "one"),
    "guided_one": ("guided", "one"),
    "random_gate": ("random", "gate"),
    "guided_gate": ("guided", "gate"),
    "guided_two": ("guided", "two"),
    "guided_all_labels": ("guided", "all_labels"),
    "guided_gru": ("guided", "gru"),
}


def prepare(seed: int) -> None:
    stream, formal, layouts = make_data(seed)
    save(CACHE / f"stream-{seed}.pt", stream)
    save(CACHE / f"formal-{seed}.pt", formal)
    save(OUT / f"go18_layouts_{seed}.json", layouts)


def design(seed: int, data: dict) -> tuple[dict, dict]:
    old = reveal(data["prior"].flatten(0, 1))
    programs, initial = compatible_rules(old)
    streams = {name: [] for name in ("guided", "random", "diagonal")}
    info = {name: [] for name in streams}
    start = time.perf_counter()
    for w, pool in enumerate(data["pools"]):
        lessons = choose_lessons(pool, programs, seed * 1000 + w)
        for name, selection in lessons.items():
            moves = pool[selection.indices].flatten(0, 1)
            streams[name].append(moves)
            info[name].append(
                dict(
                    indices=selection.indices,
                    separated=selection.separated,
                    disagreement=selection.disagreement,
                    batch_id=hashlib.sha256(moves.numpy().tobytes()).hexdigest(),
                )
            )
    return streams, dict(
        initial=initial,
        survivors=programs.size(1),
        candidates_per_window=data["pools"].size(1),
        rounds=info,
        seconds=time.perf_counter() - start,
    )


def resident(learner: FixedFloorsLearner) -> int:
    r = learner.resource()
    return sum(r[k] for k in ("parameters", "fixed_buffers", "state", "adam", "replay", "anchors"))


def update_pair(
    learner: FixedFloorsLearner,
    moves: torch.Tensor,
    serving: Counter,
    shadow: FixedFloorsLearner | None = None,
) -> tuple[dict, dict | None]:
    before = predict(learner.model, moves, serving)
    other = predict(shadow.model, moves, serving) if shadow is not None else None
    labels = reveal(moves)
    live = learner.update(labels, before)
    alternative = shadow.update(labels, other) if shadow is not None else None
    return live, alternative


def train_arm(
    seed: int,
    arm: str,
    initial: FixedFloorsLearner,
    lessons: list[torch.Tensor],
    panels: list[dict],
    *,
    checkpoint_dir: Path = CACHE,
) -> dict:
    policy = ARMS[arm][1]
    learner = copy.deepcopy(initial)
    prior = initial.model
    old_bank = bank_id(learner)
    fixed_birth = None
    if policy == "two":
        fixed_birth = learner.grow(learner.anchors.data.moves[: len(learner.anchors)])
    traces = {"stages": [snapshot(learner.model)], "trials": []}
    updates, extra, checks, trials = [], [], [], []
    serving, held_meter = Counter(), Counter()
    peak = resident(learner)
    start = time.perf_counter()
    promoted = None
    for block, validation in enumerate(panels):
        trial = GrowthTrial(learner) if policy == "gate" and learner.model.active == 1 else None
        for j in range(8):
            shadow = trial.alternative if trial else None
            row, other = update_pair(learner, lessons[8 * block + j], serving, shadow)
            updates.append(row)
            simultaneous = resident(learner)
            temporary = row["shadow_tensor_bytes"] + row["normal_bytes"]
            if trial:
                extra.append(other)
                baseline = trial.start.structural_bytes()
                simultaneous += resident(shadow) + baseline["parameters"] + baseline["fixed_buffers"]
                temporary = max(temporary, other["shadow_tensor_bytes"] + other["normal_bytes"])
            peak = max(peak, simultaneous + temporary)
            if j == 3:
                traces["stages"].append(snapshot(learner.model))
        if trial:
            traces["trials"].append(
                dict(stay=snapshot(learner.model), grow=snapshot(trial.alternative.model))
            )
            learner, record = trial.finish(prior, validation, held_meter)
            record["feedback"] = (block + 1) * 128
            trials.append(record)
            if record["decision"]["publish"]:
                promoted = record["feedback"]
            checks.append(record["metrics"])
        else:
            _, metrics = monitor({"active": learner.model}, validation, held_meter, old_prior=prior)
            checks.append(metrics)
        if policy == "all_labels":
            for moves in torch.cat(tuple(validation[k] for k in ("first", "confirm", "old"))).split(16):
                row, _ = update_pair(learner, moves, serving)
                extra.append(row)
                peak = max(peak, resident(learner) + row["shadow_tensor_bytes"] + row["normal_bytes"])
        traces["stages"].append(snapshot(learner.model))
    if bank_id(learner) != old_bank or check_floors(learner)["violations"]:
        raise RuntimeError("Published learner failed its old behavior floors")
    seconds = time.perf_counter() - start
    save(checkpoint_dir / f"{arm}-stages-{seed}.pt", traces)
    save(checkpoint_dir / f"{arm}-final-{seed}.pt", learner)
    return dict(
        initial_bank=old_bank,
        final_bank=bank_id(learner),
        floor_check=check_floors(learner),
        resource=learner.resource(),
        version=learner.version,
        updates=updates,
        extra=extra,
        checks=checks,
        trials=trials,
        promoted=promoted,
        fixed_birth=fixed_birth,
        serving_meter=dict(serving),
        held_meter=dict(held_meter),
        accounted_trial_peak=peak,
        update_seconds=seconds,
        worker_high_water_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        unique_training=512 + (384 if policy == "all_labels" else 0),
        unique_new_labels=896,
    )


def train(seed: int, *, checkpoint_dir: Path = CACHE, results_dir: Path = OUT) -> None:
    """Train from the public stream with separate output paths for independent reproduction."""
    data = restore(CACHE / f"stream-{seed}.pt")
    feeds, selection = design(seed, data)
    priors, details = {}, {}
    for kind in ("single", "gru"):
        priors[kind], details[kind] = learn_prior(seed, kind, data["prior"])
        save(checkpoint_dir / f"prior-{kind}-{seed}.pt", priors[kind])
    arms = {}
    for name, (teaching, policy) in ARMS.items():
        initial = priors["gru" if policy == "gru" else "single"]
        arms[name] = train_arm(
            seed, name, initial, feeds[teaching], data["panels"], checkpoint_dir=checkpoint_dir
        )
    save(
        results_dir / f"go18_train_{seed}.json",
        dict(seed=seed, priors=details, selection=selection, arms=arms),
    )


def arena(seed: int) -> None:
    starts = restore(CACHE / f"stream-{seed}.pt")["starts"]
    result = {}
    for name in ARMS:
        result[name] = {}
        for mode in ("frozen", "live"):
            learner = restore(CACHE / f"{name}-final-{seed}.pt")
            result[name][mode] = play_series(learner, starts, mode == "live", {}, feedback_filter=teachable)
    save(OUT / f"go18_games_{seed}.json", dict(seed=seed, starts=starts, arms=result))


def worker(job: tuple[str, int]) -> None:
    stage, seed = job
    torch.set_num_threads(1)
    start = time.perf_counter()
    for name, operation in (("prepare", prepare), ("train", train), ("arena", arena)):
        if stage in ("all", name):
            operation(seed)
    print(f"{stage} seed={seed} finished in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("all", "prepare", "train", "arena"), default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    jobs = [(args.stage, s) for s in args.seeds]
    if args.workers == 1:
        for item in jobs:
            worker(item)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(worker, jobs))
