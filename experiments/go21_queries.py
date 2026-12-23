"""Reproduce Go21 training and paired online/frozen 10×10 matches on CPU."""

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
from mqr.studies.go18_growth import bank_id, check_floors, fix_prior_floors, predict
from mqr.studies.go19_learning import measures, paired_loss
from mqr.studies.go19_roles import WIDTH, role_facts
from mqr.studies.go20_control import qualified
from mqr.studies.go20_ring import intervention_loss
from mqr.studies.go21_arena import arena, verify_arena
from mqr.studies.go21_control import online_phase
from mqr.studies.go21_ring import ARMS, QueryLearner, QueryStudent
from mqr.studies.go21_stream import SEEDS, make_data, reveal, swap_order, task_order, truth, verify_data

OUT = ROOT / "analysis/results/go21"
CACHE = ROOT / "checkpoints/go21"


def student(seed: int, arm: str) -> QueryLearner:
    model = QueryStudent(seed, arm)
    return QueryLearner(seed, model.arm, model=model, history_steps=WIDTH)


def prior(seed: int, arm: str, data: dict) -> tuple[QueryLearner, dict]:
    """Learn A/B from 32 windows. All orthogonal variants use identical initial weights."""
    learner = student(seed, arm)
    learner.adapting = False
    meter = Counter()
    accepted = 0
    for i, family in enumerate(data["prior"]):
        moves = family.reshape(-1, WIDTH)
        before = predict(learner.model, moves, meter)
        loss = paired_loss if i < 16 else intervention_loss
        step = learner.update(reveal(moves), before, protect=False, feedback_loss=loss)
        meter.update(step["meter"])
        accepted += int(step["accepted"])
    old = reveal(data["prior"])
    selectors = torch.tensor([role_facts(row)[2] for row in old.moves.tolist()])
    info = fix_prior_floors(learner, old, selectors)
    floors = check_floors(learner, meter)
    checks = []
    for panel in data["qualify"]:
        results = []
        for family in panel:
            moves = family.reshape(-1, WIDTH)
            pre = predict(learner.model, moves, meter)
            results.append(measures(pre, reveal(moves).labels))
        checks.append(qualified(results, floors))
    learner.adapting = True
    info.update(qualified=checks, accepted=accepted, prior_macs=meter["affine_macs"])
    return learner, info


def sealed_panel(formal: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent referee for four sealed panels and a separate same-board intervention."""
    panels = [formal[k].reshape(-1, WIDTH) for k in "ABCD"]
    moves = torch.cat([*panels, swap_order(panels[2])])
    return moves, torch.tensor([truth(row) for row in moves.tolist()])


@torch.no_grad()
def grade(model: QueryStudent, panel: tuple) -> dict:
    moves, targets = panel
    logits = predict(model, moves)
    parts, labels = logits.chunk(5), targets.chunk(5)
    out = {}
    for name, x, y in zip("ABCD", parts, labels):
        score = measures(x, y)
        out[name] = {k: score[k] for k in ("accuracy", "invariant", "flip", "all_four", "loss")}
    flip = labels[2] != labels[4]
    good = ((parts[2] > 0) == labels[2].bool()) & ((parts[4] > 0) == labels[4].bool())
    out["order_flip"] = float(good[flip].double().mean())
    out["order_keep"] = float(good[~flip].double().mean())
    return out


def scratch(seed: int, data: dict, panel: tuple) -> dict:
    """Isolated cold starts on the exact first 64 C or D labels, without an old anchor bank."""
    result = {}
    for name in "CD":
        learner = student(seed, "ring")
        curve = [grade(learner.model, panel)[name]]
        for family in data["stream"][task_order(seed).index(name)]:
            moves = family.reshape(-1, WIDTH)
            pre = predict(learner.model, moves)
            learner.update(reveal(moves), pre, feedback_loss=intervention_loss)
            curve.append(grade(learner.model, panel)[name])
        result[name] = curve
    return result


def train_arm(start: QueryLearner, info: dict, data: dict, panel: tuple, arm: str) -> tuple:
    learner = copy.deepcopy(start)
    learner.model.variant = arm
    if arm in ("angle", "query"):
        learner.model.clock = "off"
    if arm == "register":
        learner.model.clock = "register"
    checks = info["qualified"].copy()
    phases, stages = [], [grade(learner.model, panel)]
    for rows, panels in zip(data["stream"], data["panels"]):
        before = learner.model
        learner, models, record = online_phase(
            learner, start, rows, panels, adaptive=arm == "dynamic", eligible=all(checks[-2:])
        )
        for current, family, trace in zip([before, *models[:3]], rows, record["trace"]):
            offered = family.reshape(-1, WIDTH)
            assert (predict(current, offered) > 0).int().tolist() == trace["choices"]
            assert [truth(row) for row in offered.tolist()] == trace["labels"]
        assert bank_id(learner) == info["bank"]
        checks.append(record["old_pass"])
        phases.append(record)
        stages.extend(grade(model, panel) for model in models)
    assert len(stages) == 33 and not check_floors(learner)["violations"]
    model = learner.model
    original = model.clock
    model.clock = "off"
    no_clock = grade(model, panel)
    model.clock = original
    baseline = copy.deepcopy(model)
    baseline.decision.directions[:] = baseline.decision.directions.new_tensor([1, 0, 0])
    return learner, dict(
        initial=info, phases=phases, stages=stages, resources=learner.resource(),
        directions=model.decision.directions.tolist(), no_clock=no_clock, no_query=grade(baseline, panel),
    )


def train(seed: int, arms: tuple[str, ...]) -> None:
    data, formal, starts, manifest = make_data(seed)
    audit = verify_data(seed, data, formal, starts)
    panel = sealed_panel(formal)
    save(CACHE / f"openings-{seed}.pt", starts)
    save(OUT / f"inputs-{seed}.json", dict(
        seed=seed, order=task_order(seed), audit=audit, manifest=manifest, scratch=scratch(seed, data, panel)
    ))
    for kind in ("ring", "diagonal", "gru"):
        names = [a for a in arms if (a if a in ("diagonal", "gru") else "ring") == kind]
        if not names:
            continue
        start, info = prior(seed, kind, data)
        for arm in names:
            learner, record = train_arm(start, info, data, panel, arm)
            save(CACHE / f"{arm}-{seed}.pt", learner)
            save(OUT / f"train-{arm}-{seed}.json", dict(seed=seed, arm=arm, **record))
            final = record["stages"][-1]
            print(seed, arm, "C/D", final["C"]["all_four"], final["D"]["all_four"], flush=True)


def matches(seed: int, arm: str) -> None:
    starts = restore(CACHE / f"openings-{seed}.pt")
    learner = restore(CACHE / f"{arm}-{seed}.pt")
    series = {}
    for mode in ("live", "frozen"):
        live = mode == "live"
        result = arena(learner, starts, live=live)
        verify_arena(starts, result, live=live)
        assert not result["final_floors"]["violations"]
        series[mode] = result
    save(OUT / f"games-{arm}-{seed}.json", dict(seed=seed, arm=arm, **series))
    print(seed, arm, "live/frozen wins", series["live"]["wins"], series["frozen"]["wins"], flush=True)


def worker(job: tuple) -> None:
    torch.set_num_threads(1)
    seed, stage, arms = job
    if stage == "train":
        train(seed, arms)
    else:
        matches(seed, arms[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "arena", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("Seeds and arm names must be unique")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.stage in ("train", "all"):
            list(pool.map(worker, [(s, "train", tuple(args.arms)) for s in args.seeds]))
        if args.stage in ("arena", "all"):
            list(pool.map(worker, [(s, "arena", (a,)) for a in args.arms for s in args.seeds]))


if __name__ == "__main__":
    main()
