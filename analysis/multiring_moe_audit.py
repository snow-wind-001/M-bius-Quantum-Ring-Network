"""Frozen ring interventions on the existing Go18 and Go19 official panels."""

from __future__ import annotations

import copy
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.go17_growth import restore, save
from mqr.studies import go18_teaching, go19_roles
from mqr.studies.go17_ring import Student
from mqr.studies.go18_growth import predict, scores


RESULTS = ROOT / "analysis/results"
CACHE = ROOT / "checkpoints"


def verify_score(observed: dict, official: dict) -> None:
    if (observed["hits"], observed["n"]) != (official["hits"], official["n"]):
        raise ValueError("Frozen decisions differ from the original grading")
    if not math.isclose(observed["loss"], official["loss"], abs_tol=1e-5):
        raise ValueError("Frozen log loss differs from the original grading")


@torch.inference_mode()
def interventions(
    model: Student, single: Student, rows: torch.Tensor, labels: torch.Tensor, *, quartets: bool
) -> dict:
    """Compare paths on [N,T] ordered histories, each starting with the same zero state."""
    if model.active != 2 or single.active != 1:
        raise ValueError("Expected a connected two-ring student and a matched trained single")
    model.eval()
    single.eval()
    full, states = model(rows, return_state=True)
    first_content, second_content = [s.read(h) for s, h in zip(model.slots, states)]
    restored = model.decision((first_content + second_content).flatten(1)).squeeze(-1)
    torch.testing.assert_close(restored, full)
    only_first = copy.deepcopy(model)
    only_first.active = 1
    paths = {
        "full": full,
        "cut_edge": model(rows, cut=True),
        "hide_second_final_read": model.decision(first_content.flatten(1)).squeeze(-1),
        "skip_second_throughout": only_first(rows),
        "trained_one": single(rows),
    }
    result = {}
    for name, logits in paths.items():
        if not bool(torch.isfinite(logits).all()):
            raise ValueError(f"Nonfinite score on path {name}")
        decisions = logits > 0
        result[name] = dict(
            **scores(logits, labels),
            different_from_full=int((decisions != (full > 0)).sum()),
        )
        if quartets:
            correct = (decisions == labels.bool()).reshape(-1, 4).all(1)
            result[name].update(quartets=len(correct), correct_quartets=int(correct.sum()))
    meters = {}
    for name, candidate in (("full", model), ("skip_second_throughout", only_first), ("trained_one", single)):
        meter = Counter()
        predict(candidate, rows[:1], meter)
        meters[name] = meter["affine_macs"]
    result["affine_forward_macs_per_history"] = meters
    return result


def summarize_go18(rows: list[dict]) -> dict:
    """Equal weight per training seed, paired t interval (eight seeds, seven degrees of freedom)."""
    if len(rows) != 8:
        raise ValueError("The Go18 study has eight training seeds")
    result = {}
    for split, panel in rows[0]["panels"].items():
        result[split] = {}
        for path in ("full", "cut_edge", "hide_second_final_read", "skip_second_throughout", "trained_one"):
            scores_by_seed = [row["panels"][split][path] for row in rows]
            full = [row["panels"][split]["full"]["accuracy"] for row in rows]
            diffs = [100 * (s["accuracy"] - f) for s, f in zip(scores_by_seed, full)]
            delta = statistics.mean(diffs)
            radius = 2.3646242516 * statistics.stdev(diffs) / math.sqrt(len(rows))
            result[split][path] = dict(
                accuracy=statistics.mean(s["accuracy"] for s in scores_by_seed),
                delta_vs_full_pp=delta,
                paired_t95_pp=[delta - radius, delta + radius],
                different_from_full=sum(s["different_from_full"] for s in scores_by_seed),
                n=sum(s["n"] for s in scores_by_seed),
            )
    return result


def main() -> None:
    torch.set_num_threads(1)
    seeds = []
    for seed in go18_teaching.SEEDS:
        full = restore(CACHE / "go18" / f"guided_two-final-{seed}.pt").model
        single = restore(CACHE / "go18" / f"guided_one-final-{seed}.pt").model
        data = restore(CACHE / "go18" / f"formal-{seed}.pt")
        official = json.loads((RESULTS / f"go18_grade_{seed}.json").read_text())["arms"]
        panels = {}
        for split, rows in data.items():
            panel = interventions(full, single, rows, go18_teaching.reveal(rows).labels, quartets=False)
            for path, arm in (("full", "guided_two"), ("trained_one", "guided_one")):
                verify_score(panel[path], official[arm]["curve"][-1][split])
            panels[split] = panel
        seeds.append(dict(seed=seed, panels=panels))

    seed = 8387  # The only Go19 conditional student admitted to a shadow trial.
    branches = restore(CACHE / "go19" / f"conditional_gate-{seed}.pt")["branches"]
    data = restore(CACHE / "go19" / f"formal-{seed}.pt")
    official = json.loads((RESULTS / f"go19_grade_{seed}.json").read_text())["arms"]["conditional_gate"]
    go19 = {}
    for split, quartets in data.items():
        rows = quartets.flatten(0, 1)
        panel = interventions(branches["grow"], branches["stay"], rows, go19_roles.reveal(rows).labels, quartets=True)
        for path, branch in (("full", "grow"), ("trained_one", "stay")):
            expected = official["alternative"][branch][split]
            verify_score(panel[path], expected)
            if panel[path]["correct_quartets"] != round(expected["all_four"] * expected["quartets"]):
                raise ValueError("Quartet score differs from the original grading")
        go19[split] = panel

    save(RESULTS / "multiring_moe_audit.json", dict(
        protocol="Post-hoc inference only. Same trained weights within each ablation; trained_one is a separate matched branch.",
        go18_fixed_two=dict(per_seed=seeds, summary=summarize_go18(seeds)),
        go19_only_candidate=dict(seed=seed, published=official["published"], panels=go19),
    ))


if __name__ == "__main__":
    main()
