"""JGDB sampling for E18. All five phases retain their assigned arrival order."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.sail_go import (
    ARCHIVE, ARCHIVE_DIGEST, CHECK, SOURCE, STUDENTS, TEACH, canonical_start,
    draw_games, observe, parse_prefix, replay,
)


LENGTHS = (24, 47, 72, 101, 132)
SEED = 18039
CACHE = Path(".external/sound_go_inputs.json")
Game = tuple[int, ...]
Course = list[list[list[Game]]]


def sample(archive: Path = ARCHIVE) -> tuple[list[Course], dict]:
    """Exclude E17's entire used training range, and deduplicate across both studies."""
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_DIGEST:
            raise ValueError("JGDB release mismatch")
    old_games, previous = draw_games(archive)
    seen = {canonical_start(m) for m in old_games.values()}
    if len(seen) != 9216 or previous["train_examined"] != 7885:
        raise AssertionError("E17 exclusion mismatch")
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(LENGTHS).tolist() for _ in range(STUDENTS)]
    quota = {}
    for split, count in (("train", TEACH), ("test", CHECK)):
        jobs = [(student, phase, split, index) for student in range(STUDENTS)
                for phase in range(len(LENGTHS)) for index in range(count)]
        rng.shuffle(jobs)
        quota[split] = jobs
    skip = previous["train_examined"]
    chosen = {}
    counts = Counter()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            tar.members.clear()
            if not member.isfile() or member.size > 100_000:
                continue
            match = re.fullmatch(r"jgdb/sgf/(train|test)/\d+/\d+\.sgf", member.name)
            if not match or not quota[match[1]]:
                continue
            split = match[1]
            if split == "train" and skip:
                skip -= 1
                continue
            student, phase, _, _ = quota[split][-1]
            counts[split + "_examined"] += 1
            try:
                game = parse_prefix(tar.extractfile(member).read(), orders[student][phase])
                key = canonical_start(game)
                if key in seen:
                    raise ValueError("duplicate_opening")
                if not replay(game[:-1]).is_legal(game[-1]):
                    raise ValueError("illegal_target")
            except ValueError as error:
                counts[split + "_" + str(error).split(":")[0]] += 1
                continue
            seen.add(key)
            chosen[quota[split].pop()] = game
            if not any(quota.values()):
                break
    if any(quota.values()) or skip:
        raise ValueError("insufficient disjoint JGDB prefixes")
    courses = []
    for student in range(STUDENTS):
        phases = []
        for phase in range(len(LENGTHS)):
            phases.append([[chosen[student, phase, split, i] for i in range(count)]
                           for split, count in (("train", TEACH), ("test", CHECK))])
        courses.append(phases)
    info = {"source": SOURCE, "sha256": ARCHIVE_DIGEST, "seed": SEED, "draw": dict(counts),
            "e17_excluded": len(old_games), "old_train_files_skipped": previous["train_examined"],
            "games": len(chosen), "unique_with_e17": len(seen), "orders": orders}
    return courses, info


def encode_course(course: Course) -> tuple[list, float]:
    """Separate pre-label scores from the offline teacher's row index."""
    blocks, discrepancy = [], 0.
    for phase in course:
        sets = []
        for split in phase:
            rows = []
            for game in split:
                pos = observe(tuple(game[:-1]))
                features = pos.encode(8)
                queue = pos.writes[:, -8:][:, ::-1].reshape(len(pos.legal), -1)
                discrepancy = max(discrepancy, float(np.abs(features[:, 16:] - queue).max()))
                target = int(np.flatnonzero(pos.legal == game[-1])[0])
                rows.append((features, target))
            sets.append(rows)
        blocks.append(sets)
    if discrepancy > 1e-12:
        raise AssertionError("eight-step ring disagrees with explicit queue")
    return blocks, discrepancy


if __name__ == "__main__":
    collections, metadata = sample()
    CACHE.write_text(json.dumps([collections, metadata], separators=(",", ":")))
    with CACHE.open("rb") as file:
        print(metadata["draw"], hashlib.file_digest(file, "sha256").hexdigest())

