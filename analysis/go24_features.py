"""Post-hoc D candidate diagnostics. No changed score feeds a training step."""
from __future__ import annotations

import json
import math
from copy import deepcopy
from statistics import mean

import torch

from experiments.go24_review import MODES, OUT, SEEDS, bridge, conditions, control, load_run, study
from mqr.studies.go22_ring import Student, features, interactions


def inspect(seed: int) -> dict:
    """Recompute first D monitoring scores and remove non-target terms in the new head."""
    data = study.stream(seed)
    tasks, _ = conditions(data)
    original = load_run(study.OUT, seed)
    old = load_run(bridge.OUT, seed)
    item = load_run(OUT, seed)
    i = data["order"].index("D")
    t = 4*i
    a, b = data["rule"][2:]
    product = 12 + 6*a + b
    outputs = {}
    for mode in MODES:
        runs = item["runs"][mode]
        if mode == "complete":
            normal = original["runs"]["combined"]
        elif mode == "balanced":
            normal = runs["combined"]
        else:
            normal = old["runs"][mode]["combined"]
        trial = runs.get("forced", normal)
        receipt = trial["decisions"][t]
        assert receipt["operation"] == "grow-1"
        panels = tasks[mode]["stream"][i]["panels"]
        branch = Student("linked")
        branch.grow(3)
        branch.routes = receipt["routes"]
        branch.polarity = receipt["polarity"]
        branch.install(torch.tensor(trial["vectors"][t+1], dtype=torch.float64))
        assert branch.routes == [0,0,0,1] and branch.polarity[3] == 1
        reports = deepcopy(receipt["steps"])
        raw = reports["grow-1"]
        assert control.admit(reports) == normal["decisions"][t]["operation"]
        assert all(control.grade(branch, p) == g for p,g in zip(panels,raw["scores"]))
        assert not torch.count_nonzero(branch.theta[1])
        # The new readout starts at zero. Its first step has no replay gradients.
        start = branch.copy()
        initial = torch.tensor(normal["vectors"][t], dtype=torch.float64)
        start.bias = initial[:4].clone()
        start.weights.zero_()
        start.weights[0] = initial[4:52]
        start.theta[0] = initial[52:]
        row = tasks[mode]["stream"][i]["windows"][0]
        residual = (row.labels - start.evaluate(row.view)[0]).clamp(-2,2)
        design = interactions(features(row.view, start.theta[1], start.arm)[0])
        scale = math.cos(start.link_angle)
        corr = design.T @ residual / 16
        beta = .48 * .8 * scale * corr.sign() * (corr.abs() - .32*scale).clamp_min(0)
        delta = float((beta-branch.weights[1]).abs().max())
        assert float(branch.weights[1, product]) > 0
        other = branch.weights[1].clone()
        other[product] = 0
        branch.weights[1] -= other
        masked = [control.grade(branch,p) for p in panels]
        assert masked[2:] == raw["scores"][2:]
        before = raw["scores"][:2]
        raw["scores"] = masked
        new_choice = control.admit(reports)
        incumbent = reports["reuse"]["scores"][:2]
        gain = [ref["loss"] - g["loss"] for ref, g in zip(incumbent, masked[:2])]
        # Decompose the residual veto using the same two current panels.
        checks = dict(
            hits=all(g["hits"] > ref["hits"] for g, ref in zip(masked[:2], incumbent)),
            pairs=all(control.passed(g) for g in masked[:2]),
            loss=all(g["loss"] <= ref["loss"] - .01 for g, ref in zip(masked[:2], incumbent)),
        )
        assert all(checks.values()) == raw["checks"]["new"]
        outputs[mode] = dict(
            admitted=normal["decisions"][t]["new"], masked_admit=int(new_choice=="grow-1"),
            masked_checks=checks, masked_loss_improvement=gain,
            target_weight=float(branch.weights[1,product]), other_count=int((other.abs()>1e-12).sum()),
            other_l1=float(other.abs().sum()), step_error=delta,
            projected=raw["step"]["projected"], halvings=raw["step"]["backtracks"],
            panel_hits=[g["hits"] for g in before], masked_hits=[g["hits"] for g in masked[:2]])
    return dict(seed=seed, modes=outputs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [inspect(s) for s in SEEDS]
    summary = {}
    for mode in MODES:
        items = [r["modes"][mode] for r in rows]
        summary[mode] = dict(
            masked_failures={k:sum(not r["masked_checks"][k] for r in items)
                             for k in ("hits", "pairs", "loss")},
            mean={k:mean(r[k] for r in items) for k in ("target_weight","other_count","other_l1")},
            max_step_error=max(r["step_error"] for r in items),
            min_active=min(r["other_count"] for r in items),
            max_active=max(r["other_count"] for r in items),
            **{k:sum(r[k] for r in items) for k in ("admitted","masked_admit","projected","halvings")})
        print(mode, summary[mode])
    (OUT.parent / "go24_features.json").write_text(json.dumps(
        dict(summary=summary, streams=rows), allow_nan=False, separators=(",",":"))+"\n")
