"""Post-hoc Go21 audit: reproduce the published path, test unused expansion and protection."""

from __future__ import annotations

import argparse
import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.go21_summary import load
from experiments.go21_queries import CACHE, OUT, SEEDS, grade, make_data, prior, restore, save, sealed_panel
from mqr.studies.go18_growth import check_floors, predict
from mqr.studies.go20_control import online_phase
from mqr.studies.go20_ring import intervention_loss
from mqr.studies.go21_control import context_keys
from mqr.studies.go21_stream import WIDTH, reveal, task_order


def extra_capacity(learner, reference, block, panel, name: str, held: tuple) -> dict:
    """Force a matched *trial* after window one. Neither shadow can affect the live lineage."""
    models = {}
    _, _, receipt = online_phase(
        copy.deepcopy(learner), reference, block, panel,
        adaptive=True, eligible=True, cost_aware=False, confirm_reuse=False,
        route_keys=context_keys, track_branch_costs=True, audit_models=models,
        feedback=lambda moves, committed: reveal(moves).labels,
    )
    assert set(models) == {"reuse", "grow-1"}
    assert all(not item["violations"] for item in receipt["floors"].values())
    trial = receipt["branches"]["grow-1"]
    assert len(trial["updates"]) == 3
    cut = copy.deepcopy(models["grow-1"])
    for edge in cut.edges:
        with torch.no_grad():
            edge.weight.zero_()
            edge.bias.zero_()
    return dict(
        task=name, selected=receipt["selected"], verdict=trial["verdict"], anchor_bank=receipt["bank"],
        shadow_macs=trial["serving_meter"]["affine_macs"] + sum(
            u["meter"]["affine_macs"] for u in trial["updates"]
        ),
        scores={k: grade(model, held) for k, model in models.items()},
        cut=grade(cut, held)[name],
    )


def audit(seed: int) -> dict:
    torch.set_num_threads(1)
    data, formal, _, _ = make_data(seed)
    held = sealed_panel(formal)
    source = load("train-dynamic", seed)
    start, info = prior(seed, "ring", data)
    assert all(info["qualified"]) and info["bank"] == source["initial"]["bank"]
    base = copy.deepcopy(start)
    base.model.variant = "dynamic"
    free = copy.deepcopy(base)
    trials = []
    order = task_order(seed)
    violations = changed = 0
    assert grade(base.model, held) == source["stages"][0]
    for i, (name, block, panel) in enumerate(zip(order, data["stream"], data["panels"])):
        saved = source["phases"][i]
        assert saved["selected"] == "reuse" and not saved["branches"]
        if name in "CD" and i == order.index(name):
            trials.append(extra_capacity(base, start, block, panel, name, held))
        for w, family in enumerate(block):
            moves = family.reshape(-1, WIDTH)
            committed = predict(base.model, moves)
            alternate = predict(free.model, moves)
            batch = reveal(moves)
            assert (committed > 0).int().tolist() == saved["trace"][w]["choices"]
            base.update(batch, committed, feedback_loss=intervention_loss)
            free.update(batch, alternate, feedback_loss=intervention_loss, protect=False)
            violations += int(check_floors(free)["violations"] > 0)
            assert base.rng.getstate() == free.rng.getstate()
            assert torch.equal(base.replay.data.moves, free.replay.data.moves)
            reference = source["stages"][1 + 4 * i + w]
            assert grade(base.model, held) == reference
            changed += int(grade(free.model, held) != reference)
        if name in "CD" and i == order.index(name):
            assert trials[-1]["scores"]["reuse"] == source["stages"][4 * (i + 1)]
    saved_state = restore(CACHE / f"dynamic-{seed}.pt").model.state_dict()
    assert all(torch.equal(tensor, saved_state[k]) for k, tensor in base.model.state_dict().items())
    return dict(seed=seed, reproduced_windows=32, trials=trials, free_violations=violations,
                changed_grades=changed, unprotected_final=grade(free.model, held))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(audit, SEEDS))
    save(OUT.parent / "go21_probes.json", records)
