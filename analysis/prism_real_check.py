"""E33 post-outcome diagnostics. No new data, costs, or independent confirmation."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import re

import numpy as np

from experiments.prism_real import (
    LOCK as MAIN, PEOPLE, ROOT, OUT, by_student, download, encode, interval, require, schedule,
)
from mqr.studies.prism_real import Memory, Online, basis_of, fit_binary, replay

PLAN = ROOT / "analysis/prism_real_check_plan.md"
LOCK = "83c98f9a01aa26329e93c357f2ffb85742ed5f2ec93faacc5d385dfa6fc69932"
RESULTS = ROOT / "analysis/results/prism_real_check.json"


def centered(x: np.ndarray, y: np.ndarray, test: np.ndarray, prior: np.ndarray,
             basis: np.ndarray | None) -> np.ndarray:
    """Only the paid class-centre difference teaches the new readout. No hidden priors."""
    if len(np.unique(y)) < 2:
        return test @ prior
    a, b = x[y == 0].mean(0), x[y == 1].mean(0)
    student = Online(prior, basis)
    student.update(a - b, 1.)
    return (test - (a + b) / 2) @ student.m


def counterfactual(x: np.ndarray, y: np.ndarray, split: list, mode: str, k: int) -> np.ndarray:
    """No question answers are supplied. Rows of the output are actual, coarse and fine."""
    ids = np.r_[split[0][0], split[1][0]]
    if mode.startswith("project"):
        common = x[ids].mean(0)
        common /= np.linalg.norm(common)
        x = x - (x @ common)[:, None] * common
        x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1.e-12)
        name = "fresh" if mode.endswith("fresh") else "transfer"
        path = replay(x, y, split, name, 0, k)
        action, direction = path.target[-1], path.direction[-1]
    else:
        mem = Memory(x.shape[1])
        subsets = []
        for i in range(2):
            ix = split[i][0]
            mem.write(i, fit_binary(x[ix], y[ix]).m)
            subsets.append(ix[y[ix] == i])
        w = np.stack([mem.read(i) for i in range(2)])
        basis = basis_of(w) if mode == "transfer" else None
        prior = w.mean(0) if mode != "fresh" else np.zeros(x.shape[1])
        target = split[2][0][:k]
        exam = x[split[2][1]]
        p = target if mode != "anchors" else np.concatenate([*subsets, target])
        if mode == "anchors":
            prior = np.zeros_like(prior)
        a = centered(x[p], (y[p] > 0).astype(int), exam, prior, basis)
        q = target[y[target] > 0]
        b = centered(x[q], y[q] - 1, exam, np.zeros(x.shape[1]), basis)
        direction = np.where(b >= 0, 1, 2)
        action = np.where(a >= 0, 0, direction)
    return np.stack([action, (action > 0).astype(int), direction])


def cues(utterance: str) -> int:
    a = bool(re.search(r"\b(pickup|pick up|from|origin|starting)\b", utterance.lower()))
    b = bool(re.search(r"\b(destination|drop off|dropoff|going|headed)\b", utterance.lower()))
    return 0 if a == b else 1 if a else 2


def diagnose(payload: tuple, features: dict, encoding: dict) -> dict:
    require(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "diagnostic plan")
    examples, labels, streams, metadata = payload
    main = json.loads(OUT.read_text())
    require(main["source"] == metadata and main["plan"] == MAIN, "primary")
    require(main["encoder"]["digests"] == encoding["digests"], "representations changed")
    x = features["context"]
    pairs, held = streams[2]
    paid = labels[pairs[:, :4]]
    truth = labels[held]
    address = truth > 0
    baseline = np.stack([replay(x, labels, by_student(streams, j), "transfer", 0).target
                         for j in range(PEOPLE)])
    mixed = (paid > 0).sum(1) == 2
    both = (paid == 1).any(1) & (paid == 2).any(1)
    probe = np.array([cues(examples[i][0]) for i in held[address]])
    hit = probe > 0
    audit = dict(cue_answers=int(hit.sum()), n=int(len(probe)), cue_correct=int(
                 (probe[hit] == truth[address][hit]).sum()),
                 first_copy=float(((baseline[:, 1] > 0) == (paid[:, :1] > 0)).mean()))
    for name, use in (("balanced", mixed), ("unbalanced", ~mixed), ("both_directions", both),
                      ("missing_direction", ~both)):
        audit[name] = dict(n=int(use.sum()), action=float((baseline[use, 4] == truth[use]).mean()),
                           coarse=float(((baseline[use, 4] > 0) == address[use]).mean()))
    for role, mask, y in (("role", np.ones_like(truth, bool), address), ("fine", address, truth)):
        vectors, categories = x[held[mask]], y[mask]
        i, j = np.triu_indices(len(vectors), 1)
        cosine, same = (vectors @ vectors.T)[i, j], categories[i] == categories[j]
        audit[role] = dict(within=float(cosine[same].mean()), between=float(cosine[~same].mean()))
    draws = np.random.default_rng(3304).integers(0, PEOPLE, (10000, PEOPLE))
    arms = {}
    for k in (4, 8):
        for mode in ("transfer", "fresh", "mean", "anchors", "assistant", "project", "project_fresh"):
            view = features["assistant"] if mode == "assistant" else x
            policy = "transfer" if mode == "assistant" else mode
            a = np.stack([counterfactual(view, labels, by_student(streams, i), policy, k)
                          for i in range(PEOPLE)])
            arms[mode + str(k)] = dict(action=(a[:, 0] == truth).mean(1),
                                      role=(a[:, 1] == address).mean(1),
                                      fine=((a[:, 2] == truth) & address).sum(1) / address.sum(1))
    scores = {k: {a: float(q.mean()) for a, q in v.items()} for k, v in arms.items()}
    difference = {k: {a: interval(arms["transfer4"][a] - q, draws) for a, q in v.items()}
                  for k, v in arms.items() if k != "transfer4"}
    return dict(plan=LOCK, primary=MAIN, diagnostic=audit, scores=scores, contrasts=difference,
                change_vs_primary=interval(arms["transfer4"]["action"] -
                                           (baseline[:, 4] == truth).mean(1), draws))


def run(payload: tuple, features: dict, encoding: dict, verify: bool = False) -> None:
    result = diagnose(payload, features, encoding)
    if verify:
        require(json.loads(RESULTS.read_text()) == result, "result changed")
    else:
        RESULTS.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(dict(verified=verify, diagnostics=result["diagnostic"], scores=result["scores"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    payload = schedule(download())
    run(payload, *encode(payload[0]), verify=args.verify)
