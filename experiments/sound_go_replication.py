"""Replicate the E18 direction diagnostic on unused games from JGDB train."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.sail_go import (
    ARCHIVE, ARCHIVE_DIGEST, CHECK, STUDENTS, TEACH, canonical_start, draw_games,
    parse_prefix, replay,
)
from experiments.sound_go import POLICIES, contrast, load_inputs, run_policy
from experiments.sound_go_data import LENGTHS, Course, encode_course
from experiments.sound_go_extra import run_variant


SEED = 18149
RESULT = Path("analysis/results/sound_go_replication.json")


def independent_courses() -> tuple[list[Course], dict]:
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_DIGEST:
            raise ValueError("archive mismatch")
    first, old_counts = draw_games(ARCHIVE)
    second, info = load_inputs()
    seen = {canonical_start(game) for game in first.values()}
    seen.update(canonical_start(tuple(game)) for stream in second for stage in stream
                for split in stage for game in split)
    excluded = len(seen)
    if excluded != 24576:
        raise ValueError("E17/E18 exclusion mismatch")
    skip = old_counts["train_examined"] + info["draw"]["train_examined"]
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(LENGTHS).tolist() for _ in range(STUDENTS)]
    jobs = [(i, j, split, k) for i in range(STUDENTS) for j in range(len(LENGTHS))
            for split, size in enumerate((TEACH, CHECK)) for k in range(size)]
    rng.shuffle(jobs)
    chosen, counts = {}, Counter()
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for member in tar:
            tar.members.clear()
            if not member.isfile() or member.size > 100_000:
                continue
            if not re.fullmatch(r"jgdb/sgf/train/\d+/\d+\.sgf", member.name):
                continue
            if counts["skip"] < skip:
                counts["skip"] += 1
                continue
            counts["examined"] += 1
            student, phase, _, _ = jobs[-1]
            try:
                game = parse_prefix(tar.extractfile(member).read(), orders[student][phase])
                opening = canonical_start(game)
                if opening in seen:
                    raise ValueError("duplicate_opening")
                if not replay(game[:-1]).is_legal(game[-1]):
                    raise ValueError("illegal_target")
            except ValueError as error:
                counts[str(error).split(":")[0]] += 1
                continue
            chosen[jobs.pop()] = game
            seen.add(opening)
            if not jobs:
                break
    if jobs:
        raise RuntimeError("not enough new games")
    streams = [[[[chosen[i, j, split, k] for k in range(size)]
                 for split, size in enumerate((TEACH, CHECK))]
                for j in range(len(LENGTHS))] for i in range(STUDENTS)]
    metadata = {"excluded": excluded, "total_distinct": len(seen), "games": len(chosen),
                "orders": orders, "draw": dict(counts), "source_split": "train only, internal holdout",
                "seed": SEED, "archive_digest": ARCHIVE_DIGEST}
    return streams, metadata


def replicate(job: tuple[int, Course]) -> dict:
    index, stream = job
    blocks, _ = encode_course(stream)
    controller = run_policy(blocks, POLICIES["active"])
    results = {mode: run_variant(blocks, controller["phases"], mode, SEED + index + 100)
               for mode in ("replay", "fisher", "permuted")}
    if len({v["paid"] for v in results.values()}) != 1:
        raise AssertionError("spending differs")
    return results


def summarize_replica(records: list[dict]) -> dict:
    indices = np.random.default_rng(SEED + 1).integers(len(records), size=(10_000, len(records)))
    summary = {name: {key: float(np.mean([r[name][key] for r in records]))
                      for key in fields if key != "phases"}
               for name, fields in records[0].items()}
    comparisons = {}
    for other in ("replay", "permuted"):
        comparisons[other] = {
            metric: contrast(np.array([r["fisher"][metric] - r[other][metric] for r in records]), indices)
            for metric in ("paid", "online", "later", "old", "fifth")}
    passed = (all(group["online"][1] > 0 and group["old"][2] < 0 for group in comparisons.values())
              and summary["fisher"]["flips"] == 0)
    return {"mean": summary, "fisher_minus": comparisons, "joint": passed}


def main() -> None:
    start = time.perf_counter()
    streams, metadata = independent_courses()
    print(metadata["draw"], flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(replicate, enumerate(streams)))
    report = summarize_replica(records)
    out = {"source": metadata, "streams": records, "summary": report,
           "wall_seconds": time.perf_counter() - start}
    RESULT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print(report["joint"], report["fisher_minus"])


if __name__ == "__main__":
    main()

