"""Run the paid online role-learning, dispatch and growth study on CPU."""

from __future__ import annotations

import argparse
import copy
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.go17_growth import restore, save
from mqr.studies.go17_arena import play_series
from mqr.studies.go18_growth import FixedFloorsLearner, bank_id, check_floors, fix_prior_floors, predict
from mqr.studies.go19_learning import paired_loss
from mqr.studies.go19_roles import WIDTH, legend, live_view, role_facts
from mqr.studies.go20_control import issue, online_phase, probe, qualified, reserve
from mqr.studies.go20_ring import RoutedRingStudent, SelectiveGRU, intervention_loss
from mqr.studies.go20_rotation import RotationLearner
from mqr.studies.go20_stream import SEEDS, TRAIN, answer, make_data, reveal

CACHE, OUT = ROOT / "checkpoints/go20", ROOT / "analysis/results/go20"
ARMS = (
    "tagged",
    "single",
    "dense",
    "fixed_sparse",
    "independent",
    "permutation",
    "pool",
    "adaptive",
    "gru",
    "angle_one",
    "angle_adaptive",
    "angle_table",
    "angle_economy",
    "angle_economy_pool",
    "selective_gru",
)
SELECT = {
    "independent",
    "permutation",
    "pool",
    "adaptive",
    "angle_adaptive",
    "angle_economy",
    "angle_economy_pool",
}
FOLLOWUP_ARMS = ("angle_table", "angle_economy", "reuse_first")
SELECT.add("reuse_first")


def prepare(seed: int) -> None:
    stream, formal, starts, signatures = make_data(seed)
    for name, value in (("stream", stream), ("formal", formal), ("starts", starts)):
        save(CACHE / f"{name}-{seed}.pt", value)
    save(OUT / f"go20_layouts_{seed}.json", signatures)


def prior(seed: int, code: str, data: dict):
    student = SelectiveGRU(seed) if code == "selective_gru" else RoutedRingStudent(seed, code=code)
    learner = FixedFloorsLearner(seed, student.arm, model=student, history_steps=WIDTH)
    meter, steps = Counter(), []
    for w, family in enumerate(data["prior"]):
        moves = family.reshape(-1, WIDTH)
        logits = predict(learner.model, moves, meter)
        batch = reveal(moves)
        steps.append(
            learner.update(
                batch, logits, protect=False, feedback_loss=paired_loss if w < 16 else intervention_loss
            )
        )
    old = reveal(data["prior"])
    selectors = torch.tensor([role_facts(row)[2] for row in old.moves.tolist()])
    evidence = fix_prior_floors(learner, old, selectors)
    floors = check_floors(learner, meter)
    checks = [[probe(learner.model, family, meter) for family in panel] for panel in data["qualify"]]
    evidence.update(
        floors=floors,
        qualified=[qualified(pair, floors) for pair in checks],
        checks=checks,
        accepted=sum(u["accepted"] for u in steps),
        paid=512,
        qualification_feedback=64,
        affine_macs=meter["affine_macs"] + sum(u["meter"]["affine_macs"] for u in steps),
    )
    return learner, evidence


def initial_learner(seed: int, name: str, start):
    learner = copy.deepcopy(start)
    if name.startswith("angle_") or name == "reuse_first":
        # Begin with the identical paid prior, including all weights, moments, replay, and floors.
        rotated = RotationLearner(seed, "single", model=learner.model, history_steps=WIDTH)
        rotated.__dict__.update(learner.__dict__)
        learner = rotated
        learner.model.angle_scope = {"angle_table": "context", "reuse_first": "residual"}.get(name, "ring")
        if name in ("angle_table", "reuse_first"):
            learner.model.base_angles = learner.model.base_angles.repeat(2, 1)
    learner.model.edge_mode = name if name in ("independent", "permutation") else "orthogonal"
    if name in ("pool", "angle_economy_pool"):
        reserve(learner)
    if name in ("fixed_sparse", "dense"):
        issue(learner, seed % 2 if seed not in SEEDS else SEEDS.index(seed) % 2, both=name == "dense")
    return learner


def train_arm(seed: int, name: str, start, initial: dict, data: dict) -> dict:
    learner = initial_learner(seed, name, start)
    history = list(initial["qualified"])
    stages, records = [copy.deepcopy(learner.model)], []
    for rows, panels in zip(data["stream"], data["panels"]):
        learner, additions, rec = online_phase(
            learner,
            start,
            rows,
            panels,
            adaptive=name in SELECT,
            eligible=all(history[-2:]),
            cost_aware=name.startswith("angle_economy") or name == "reuse_first",
            confirm_reuse=name == "reuse_first",
        )
        history.append(rec["old_pass"])
        records.append(rec)
        stages.extend(additions)
    assert initial["bank"] == bank_id(learner) and not check_floors(learner)["violations"]
    save(CACHE / f"{name}-{seed}.pt", dict(stages=stages, final=learner))
    return dict(initial=initial, phases=records, final=learner.resource(), bank=bank_id(learner))


def train(seed: int, arms: tuple) -> None:
    data = restore(CACHE / f"stream-{seed}.pt")
    kinds = {a: a if a in ("tagged", "gru", "selective_gru") else "local" for a in arms}
    for code in sorted(set(kinds.values())):
        start, initial = prior(seed, code, data)
        for arm in arms:
            if code == kinds[arm]:
                record = train_arm(seed, arm, start, initial, data)
                save(OUT / f"go20_train_{arm}_{seed}.json", record)
                print(f"trained {seed} {arm}", flush=True)


def arena(seed: int, arm: str) -> None:
    starts = restore(CACHE / f"starts-{seed}.pt")
    result = {}
    for mode in (
        ("live", "frozen")
        if arm in ("single", "adaptive", "angle_adaptive", "angle_table", "angle_economy", "reuse_first")
        else ("live",)
    ):
        learner = restore(CACHE / f"{arm}-{seed}.pt")["final"]
        result[mode] = play_series(
            learner,
            starts,
            mode == "live",
            {},
            history_view=live_view,
            feedback_rule=answer,
            feedback_filter=lambda row: legend(row) in TRAIN,
        )
        result[mode]["final_floors"] = check_floors(learner)
    save(OUT / f"go20_games_{arm}_{seed}.json", result)


def worker(job) -> None:
    phase, seed, arms = job
    torch.set_num_threads(1)
    if phase == "prepare":
        prepare(seed)
    elif phase == "train":
        train(seed, arms)
    elif phase == "arena":
        arena(seed, arms[0])
    print(f"{phase} {seed} {','.join(arms)} done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "train", "arena"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--arms", choices=(*ARMS, "reuse_first"), nargs="+", default=ARMS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    jobs = (
        [(args.stage, seed, (arm,)) for seed in args.seeds for arm in args.arms]
        if args.stage == "arena"
        else [(args.stage, seed, tuple(args.arms)) for seed in args.seeds]
    )
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(worker, jobs))
