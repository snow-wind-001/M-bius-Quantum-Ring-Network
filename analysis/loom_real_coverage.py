"""E32. Select a feasible calendar without inspecting any rating values."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import zipfile

import numpy as np

from experiments.harbor_natural import ARCHIVE, DATA, ROOT
from experiments.keel_ratings import CACHE
from experiments.arc_real import TITLES
from experiments.sail_human import genre_mask
from mqr.studies.arc_real import require, timeline

PLAN = ROOT / "analysis/loom_real_coverage.md"
LOCK = "224b7142bb61df7109df42816c6e49824f77e337fca1a0bf5be5d6ed2dd4c838"
OUT = ROOT / "analysis/results/loom_real_coverage.json"
JAN = 978307200
DAY = 86400
FENCES = ("raw", "new_target", "january", "new_both")


def metadata() -> tuple[np.ndarray, np.ndarray]:
    """Parse only user, film and time fields. The third column is always zero."""
    require(sha256(DATA.read_bytes()).hexdigest() == ARCHIVE, "archive")
    require(sha256(CACHE.read_bytes()).hexdigest() == TITLES, "titles")
    with zipfile.ZipFile(DATA) as handle:
        films = handle.read("ml-1m/movies.dat").decode("latin1").splitlines()
        with handle.open("ml-1m/ratings.dat") as rows:
            def sequence():
                for row in rows:
                    u, i, _, t = row.split(b"::")
                    yield int(u)
                    yield int(i)
                    yield 0
                    yield int(t)
            data = np.fromiter(sequence(), dtype=np.int64).reshape(-1, 4)
    tags = {int(line.split("::")[0]): line.split("::")[-1].split("|") for line in films}
    names = sorted({v for labels in tags.values() for v in labels})
    genre = np.zeros((max(tags) + 1, len(names)))
    for k, labels in tags.items():
        genre[k, [names.index(v) for v in labels]] = 1.
    return data, genre_mask(genre, names)


def last_used(rows: np.ndarray) -> int:
    """Last E31 completed episode or complete revisit, under E31's original time bounds."""
    last = -1
    for _ in range(2):
        parts = timeline(rows)
        if len(parts) < 8:
            return last
        last = int(parts[11 if len(parts) == 12 else 7][-1, 3])
        if len(parts) < 12:
            return last
        rows = rows[rows[:, 3] > last]
    return last


def windows(records: np.ndarray, domain: np.ndarray) -> tuple[np.ndarray, list, list]:
    """The E32 split uses the same 2,400 public accounts as E13. All other users are held out."""
    ordered = records[np.lexsort((records[:, 1], records[:, 3], records[:, 0]))]
    users = np.split(ordered, np.flatnonzero(np.diff(ordered[:, 0])) + 1)
    starts = sorted(u[0, 3] for u in users)
    cutoff, a, b = (starts[k] for k in (2400, 4200, 5120))
    public = ordered[ordered[:, 3] < cutoff]
    people = [u for u in users if u[0, 3] >= cutoff]
    require(len(people) == 3640 and len(public) == 354694, "fence")
    require(not np.isin([u[0, 0] for u in people], public[:, 0]).any(), "account overlap")
    gates = []
    for u in people:
        bound = a if u[0, 3] < a else b if u[0, 3] < b else np.inf
        end = last_used(u[u[:, 3] < bound])
        d = domain[u[:, 1]]
        gates.append((u[d == 0], u[d == 1], end))
    return public, people, gates


def paths(pair: tuple, side: int, n: int, m: int, key: str) -> tuple:
    """Return partial or full trajectories and an optional old-topic revisit."""
    require(key in FENCES and side in (0, 1), "design")
    old, target, end = pair[side], pair[1 - side], pair[2]
    if key == "new_both":
        old = old[old[:, 3] > end]
    if len(old) < n:
        return ()
    history = old[:n]
    start = int(history[-1, 3]) + DAY
    if key in ("new_target", "january"):
        start = max(start, end + 1)
    if key == "january":
        start = max(start, JAN)
    usable = target[np.searchsorted(target[:, 3], start):]
    if len(usable) < m:
        return history,
    support = usable[:m]
    exam = usable[np.searchsorted(usable[:, 3], support[-1, 3], side="right"):][:8]
    if len(exam) < 8:
        return history, support
    after = old[np.searchsorted(old[:, 3], exam[-1, 3], side="right"):][:4]
    return (history, support, exam, after) if len(after) == 4 else (history, support, exam)


def run() -> dict:
    require(sha256(PLAN.read_bytes()).hexdigest() == LOCK, "coverage plan")
    data, domain = metadata()
    _, _, gates = windows(data, domain)
    result = {}
    for fence in FENCES:
        result[fence] = {}
        for n in (8, 16, 24):
            for m in (4, 8):
                k = f"{n}_{m}"
                lengths = np.array([[len(paths(g, side, n, m, fence)) for side in (0, 1)] for g in gates])
                result[fence][k] = dict(unique=[int((lengths.max(1) >= j).sum()) for j in range(1, 5)],
                                        directions=(lengths >= 3).sum(0).tolist(),
                                        two=int((lengths.min(1) >= 3).sum()))
    return dict(plan=LOCK, archive=ARCHIVE, cache=TITLES, coverage=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.verify:
        require(result == json.loads(OUT.read_text()), "coverage changed")
    else:
        OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
