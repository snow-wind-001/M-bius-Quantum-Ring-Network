"""Run the two-intervention Go study with sealed role bijections and single-ring qualification."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.go17_growth import restore, save
from experiments.go18_feedback_growth import resident
from mqr.studies.go17_arena import play_series
from mqr.studies.go18_growth import (
    FixedFloorsLearner,
    GrowthTrial,
    bank_id,
    check_floors,
    fix_prior_floors,
    predict,
)
from mqr.studies.go19_learning import RoleStudent, growth_decision, paired_loss, panel, qualification
from mqr.studies.go19_roles import (
    READOUT_SEEDS,
    SEEDS,
    WIDTH,
    answer,
    live_view,
    make_data,
    reveal,
    role_facts,
    teachable,
    teaching_windows,
)

CACHE, OUT = ROOT / "checkpoints/go19", ROOT / "analysis/results"
# Public address, group examples, train on the indicated interventions, capacity policy.
ARMS = {
    "physical_scatter": (False, False, False, "one"),
    "physical_group": (False, True, False, "one"),
    "physical_pair": (False, True, True, "one"),
    "role_scatter": (True, False, False, "one"),
    "role_group": (True, True, False, "one"),
    "role_pair": (True, True, True, "one"),
    "role_gate": (True, True, True, "gate"),
    "gru_pair": (True, True, True, "gru"),
}
READOUT_ARMS = {
    "role_pair": ARMS["role_pair"],
    "conditional_group": (True, True, False, "one"),
    "conditional_pair": (True, True, True, "one"),
    "conditional_gate": (True, True, True, "gate"),
}


def arms_for(seed: int) -> dict:
    return READOUT_ARMS if seed in READOUT_SEEDS else ARMS


def prior_kind(arm: str) -> str:
    return "conditional" if arm.startswith("conditional_") else ("gru" if arm == "gru_pair" else "single")


def prepare(seed: int) -> None:
    stream, formal, starts, layouts = make_data(seed)
    for name, data in (("stream", stream), ("formal", formal), ("starts", starts)):
        save(CACHE / f"{name}-{seed}.pt", data)
    save(OUT / f"go19_layouts_{seed}.json", layouts)


def old_student(seed: int, kind: str, windows: torch.Tensor):
    arm = "gru" if kind == "gru" else "single"
    model = RoleStudent(seed, arm, aligned=False, conditional=kind == "conditional")
    learner = FixedFloorsLearner(seed, arm, model=model, history_steps=WIDTH)
    accepted = 0
    for rows in windows:
        before = predict(learner.model, rows)
        accepted += learner.update(reveal(rows), before, protect=False)["accepted"]
    old = reveal(windows)
    selectors = torch.tensor([role_facts(row)[2] for row in old.moves.tolist()])
    return learner, dict(accepted=accepted, feedback=len(old), **fix_prior_floors(learner, old, selectors))


def train_arm(seed: int, arm: str, prior, data: dict, directory: Path) -> dict:
    aligned, grouped, paired, policy = arms_for(seed)[arm]
    learner = copy.deepcopy(prior)
    learner.model.aligned = aligned
    updates, extra, qualifications = [], [], []
    stages = [copy.deepcopy(learner.model)]
    receipt = branch_states = trial = None
    meter = Counter()
    bank = bank_id(learner)
    peak = resident(learner)
    started = time.perf_counter()
    kwargs = {"feedback_loss": paired_loss} if paired else {}
    for idx, rows in enumerate(teaching_windows(data["teaching"], grouped), 1):
        before = predict(learner.model, rows, meter)
        if trial is not None:
            other = predict(trial.alternative.model, rows, meter)
        batch = reveal(rows)
        result = learner.update(batch, before, **kwargs)
        updates.append(result)
        occupancy = resident(learner)
        transient = result["normal_bytes"] + result["shadow_tensor_bytes"]
        if trial is not None:
            shadow = trial.alternative
            alt = shadow.update(batch, other, **kwargs)
            extra.append(alt)
            frozen = trial.start.structural_bytes()
            occupancy += resident(shadow) + frozen["parameters"] + frozen["fixed_buffers"]
            transient = max(transient, alt["normal_bytes"] + alt["shadow_tensor_bytes"])
        peak = max(peak, occupancy + transient)
        if idx in (24, 32):
            qs, old = data["qualifications"][int(idx == 32)]
            new_scores = panel({"single": learner.model}, qs, meter)
            old_scores = panel({"single": learner.model, "prior": prior.model}, old, meter)
            floors = check_floors(learner, meter)
            qualifications.append(
                dict(
                    new=new_scores,
                    old=old_scores,
                    floors=floors,
                    verdict=qualification(new_scores, old_scores, floors),
                )
            )
            if idx == 32 and policy == "gate" and all(v["verdict"]["passed"] for v in qualifications):
                trial = GrowthTrial(learner)
        if idx == 40:
            models = {"stay": learner.model}
            if trial is not None:
                trial.check_matched()
                models.update(start=trial.start, grow=trial.alternative.model)
            scored = {
                k: panel(models if k != "old" else dict(**models, prior=prior.model), v, meter)
                for k, v in data["admission"].items()
            }
            receipt = dict(panels=scored, tested=trial is not None, published=False)
            if trial is not None:
                floors = {
                    k: check_floors(v, meter) for k, v in (("stay", learner), ("grow", trial.alternative))
                }
                verdict = growth_decision(scored, floors)
                receipt.update(
                    verdict=verdict,
                    floors=floors,
                    birth=trial.birth,
                    bank=trial.bank,
                    published=verdict["publish"],
                )
                branch_states = {k: copy.deepcopy(v) for k, v in models.items()}
                if verdict["publish"]:
                    trial.alternative.version = max(learner.version + 1, trial.alternative.version)
                    learner = trial.alternative
        if idx % 8 == 0:
            stages.append(copy.deepcopy(learner.model))
    if bank != bank_id(learner) or check_floors(learner)["violations"]:
        raise RuntimeError("The deployed model lost its frozen old floors")
    save(directory / f"{arm}-{seed}.pt", dict(stages=stages, branches=branch_states, final=learner))
    used = [u["meter"]["affine_macs"] for u in updates + extra]
    macs = (
        sum(used) + meter["affine_macs"] + (trial.birth["meter"]["affine_macs"] if trial is not None else 0)
    )
    return dict(
        qualification=qualifications,
        admission=receipt,
        updates=updates,
        shadow=extra,
        bank=bank,
        new_teaching=640,
        monitoring=352,
        actual_training_uses=16 * (len(updates) + len(extra)),
        seconds=time.perf_counter() - started,
        accounted_peak=peak,
        affine_macs=macs,
        resources=learner.resource(),
        floors=check_floors(learner),
        version=learner.version,
    )


def train(seed: int, *, directory: Path = CACHE, results: Path = OUT) -> None:
    data = restore(CACHE / f"stream-{seed}.pt")
    priors, old = {}, {}
    arms = arms_for(seed)
    for kind in sorted({prior_kind(arm) for arm in arms}):
        priors[kind], old[kind] = old_student(seed, kind, data["prior"])
        save(directory / f"prior-{kind}-{seed}.pt", priors[kind])
    records = {name: train_arm(seed, name, priors[prior_kind(name)], data, directory) for name in arms}
    save(results / f"go19_train_{seed}.json", dict(seed=seed, old=old, arms=records))


def play(learner, starts: list, live: bool) -> dict:
    return play_series(
        learner, starts, live, {}, history_view=live_view, feedback_rule=answer, feedback_filter=teachable
    )


def arena(seed: int) -> None:
    starts = restore(CACHE / f"starts-{seed}.pt")
    result = {}
    for arm in arms_for(seed):
        result[arm] = {
            mode: play(restore(CACHE / f"{arm}-{seed}.pt")["final"], starts, mode == "live")
            for mode in ("frozen", "live")
        }
    save(OUT / f"go19_games_{seed}.json", result)


def worker(job) -> None:
    phase, seed = job
    torch.set_num_threads(1)
    for key, fn in (("prepare", prepare), ("train", train), ("arena", arena)):
        if phase in ("all", key):
            fn(seed)
    print(f"{phase} seed={seed} complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("prepare", "train", "arena", "all"), default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS + READOUT_SEEDS)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(worker, [(args.stage, s) for s in args.seeds]))
