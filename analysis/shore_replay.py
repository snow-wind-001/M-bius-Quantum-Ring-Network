"""Exactly replay the two E19 CPU archives using the recorded language features.

This runs shore_study.run and shore_words.run only. No GPU extraction, live
sessions, matched-budget reruns or chained tasks are involved.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments import shore_study as study, shore_words as words


OUT = study.DATA / "shore_replay.json"
WORDS_FIELDS = ("total", "prior", "calibrate", "new", "texts", "online", "before",
                "after", "old", "end", "signs")


def canonical(value: object) -> bytes:
    """Compare serialized numeric values without tolerance or rounding."""
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def strip_study_times(rows: dict) -> int:
    """Remove timers only at their known locations. Input is a private in-memory copy."""
    removed = 0
    for student in rows.values():
        for course in student["prefix"].values():
            for unit in course:
                del unit["ms"]
                removed += 1
        for controls in student["forks"].values():
            for trial in controls.values():
                del trial["ms"]
                removed += 1
                for unit in trial["course"]:
                    del unit["ms"]
                    removed += 1
    return removed


def word_summary(rows: dict) -> dict:
    """Rebuild all archive means and paired intervals from the replayed rows."""
    arrays = {mode: {key: np.asarray([rows[str(s)][mode][key] for s in words.SEEDS])
                     for key in WORDS_FIELDS} for mode in words.MODES}
    means = {mode: {key: x.mean() for key, x in values.items()} for mode, values in arrays.items()}
    # The archived words experiment uses the paired sampler's fixed seed 17771.
    n = len(words.SEEDS)
    indices = np.random.default_rng(17771).integers(n, size=(10_000, n))
    differences = {}
    for mode, fields in arrays.items():
        if mode == "correct":
            continue
        differences[mode] = {}
        for key, data in fields.items():
            delta = (arrays["correct"][key] - data).astype(float)
            bounds = np.quantile(delta[indices].mean(axis=1), [.025, .975])
            differences[mode][key] = [float(delta.mean()), *bounds.tolist()]
    return {"means": means, "correct_minus": differences}


def counts(name: str, rows: dict) -> dict:
    """Count executed training only. A stored prefix shared by forks is charged once."""
    blocks, games, paid = 0, 0, 0
    for student in rows.values():
        if name == "shore_study":
            courses = list(student["prefix"].values())
            courses.extend(row["course"] for controls in student["forks"].values()
                           for row in controls.values())
        else:
            courses = [row["blocks"] for row in student.values()]
        for course in courses:
            for row in course:
                if len(row["games"]) != 4:
                    raise AssertionError("incomplete course block")
                blocks += 1
                games += len(row["games"])
                paid += row["paid"]
    return {"students": len(rows), "blocks": blocks, "games": games,
            "decisions": games * 32, "paid": paid}


def check_archive(module, pool: ProcessPoolExecutor) -> dict:
    """Use the public single-seed entry point and compare every archived field."""
    name = module.OUT.stem
    raw = module.OUT.read_bytes()
    expected = json.loads(raw)
    fresh = {"plan": study.digest(module.PLAN), "text": study.digest(module.TEXT)}
    key = "students" if module is study else "rows"
    if module is study:
        fresh["protocol"] = study.digest(study.PROTOCOL)
        del expected["wall_seconds"]
    if set(expected[key]) != set(map(str, module.SEEDS)) or len(module.SEEDS) != 32:
        raise ValueError(f"unexpected seed set in {name}")
    fresh[key] = {}
    for i, (scheduled, (seed, row)) in enumerate(zip(module.SEEDS, pool.map(module.run, module.SEEDS),
                                                    strict=True), 1):
        if scheduled != seed:
            raise AssertionError("student identity changed")
        fresh[key][str(seed)] = row
        if i % 8 == 0:
            print(f"{name} {i}/{len(module.SEEDS)}", flush=True)
    removed = 0
    if module is study:
        removed = strip_study_times(fresh[key])
        if removed != strip_study_times(expected[key]):
            raise AssertionError("unexpected number of study timers")
    else:
        fresh.update(word_summary(fresh[key]))
    mismatches = [seed for seed, row in fresh[key].items()
                  if canonical(row) != canonical(expected[key][seed])]
    if raw != module.OUT.read_bytes():
        raise RuntimeError("reference archive changed during replay")
    left, right = canonical(fresh), canonical(expected)
    return {
        "match": left == right, "mismatched_seeds": mismatches,
        "mismatched_metadata_or_aggregates": sorted(
            k for k in (set(expected) | set(fresh)) - {key}
            if k not in fresh or k not in expected or canonical(fresh[k]) != canonical(expected[k])),
        "archive_sha256": sha256(raw).hexdigest(), "normalized_archive_sha256": sha256(right).hexdigest(),
        "normalized_replay_sha256": sha256(left).hexdigest(),
        "ignored_timers": {"wall_seconds": 1, "ms": removed} if module is study else {},
        "counts": counts(name, fresh[key]),
    }


def replay(workers: int = 3) -> dict:
    if workers not in (1, 2, 3):
        raise ValueError("one to three CPU workers required")
    paths: tuple[Path, ...] = (study.TEXT, study.PLAN, study.PROTOCOL, words.PLAN)
    inputs = {p: study.digest(p) for p in paths}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        audits = {module.OUT.stem: check_archive(module, pool) for module in (study, words)}
    if any(study.digest(p) != value for p, value in inputs.items()):
        raise RuntimeError("plan, protocol or frozen input changed during replay")
    totals = {k: sum(v["counts"][k] for v in audits.values())
              for k in ("students", "blocks", "games", "decisions", "paid")}
    return {"match": all(v["match"] for v in audits.values()),
            "inputs": {p.name: value for p, value in inputs.items()}, "studies": audits,
            "total_execution": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    result = replay(parser.parse_args().workers)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["match"]:
        raise ArithmeticError("archive mismatch, see shore_replay.json")
    print(result["total_execution"])

