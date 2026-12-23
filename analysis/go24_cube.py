"""Full-domain evaluation of archived cohort-IV checkpoints, including admission forks.

Run at the repository or extracted supplement root with PYTHONPATH=. and --workers 3.
The --summarize option only recounts the archived checkpoint hits. No fitting occurs.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import torch

from experiments import go23_expansion as study
from experiments import go24_review as review
from mqr.studies.go22_control import choices, scores
from mqr.studies.go22_ring import Student, View


OUT = Path("analysis/results")
ARCHIVE = OUT / "go24_cube_records.json.gz"
N = 4096
PAIRS = N // 2
KEYS = "ABCD"
WORDS = torch.tensor(list(product((-1., 1.), repeat=12)), dtype=torch.float64)
# Already canonical. Local signs stay fixed across keys. All arms use unit retention.
VIEWS = [View(WORDS.reshape(N, 2, 6), torch.zeros(N, 2, 6, dtype=torch.long),
              torch.full((N,), k, dtype=torch.long)) for k in range(4)]


def new_model(arm: str) -> Student:
    """Recover the architecture and post-prior discrete choices in go23_expansion.fit."""
    fixed = arm.startswith("fixed")
    model = Student("mixed" if fixed else "guard" if arm == "sign"
                    else "dynamic" if "isolated" in arm else "linked")
    if not fixed and not arm.startswith("expand"):
        model.polarity = [1]*4
    model.shared_memory = arm.startswith("shared")
    return model


def trajectories(seed: int, data: dict):
    """Yield each archived path once. Forced rows only exist for actual paired forks."""
    prior = review.load_run(study.OUT, seed)
    bridge = review.load_run(review.bridge.OUT, seed)
    follow = review.load_run(review.OUT, seed)
    for packet in (prior, bridge, follow):
        assert all(packet[k] == data[k] for k in ("seed", "order", "rule"))
    assert prior["layouts"] == data["checked_layouts"]
    assert set(prior["runs"]) == set(study.ARMS)
    for arm in study.ARMS:
        yield "complete", arm, prior["runs"][arm]
    assert set(follow["runs"]) == set(review.MODES + review.EXTRA)
    for mode, runs in follow["runs"].items():
        base = set(review.ARMS) if mode in review.MODES else {"combined"}
        assert set(runs) - {"forced", "correlation"} == base
        for arm, row in runs.items():
            if arm == "correlation":
                continue
            if row.get("source") == "go23":
                assert mode == "complete" and arm in study.ARMS
                continue
            if row.get("source") == "go23_bridge":
                row = bridge["runs"][mode][arm]
            yield mode, arm, row


def pair_hits(good: torch.Tensor, axes: tuple[int, int]) -> list[int]:
    """Count both-correct pairs by reducing one binary dimension of the full cube."""
    z = good.view((2,) * 12)
    return [int(z.all(dim=i).sum()) for i in axes]


class Cube:
    """One stream's sign rules, sealed row indices and memoized exact fitted scores."""

    def __init__(self, data: dict) -> None:
        i, j, k, l = data["rule"]
        assert i != k and j != l
        self.axes = [(i, j+6)] * 3 + [(k, l+6)]
        x = WORDS[:, i]
        self.targets = torch.stack([x, x, -x, WORDS[:, k]*WORDS[:, l+6]])
        self.sealed = []
        for index, batch in enumerate(data["sealed"]):
            ids = (batch.view.signs.flatten(1) > 0).long() @ (2**torch.arange(11, -1, -1))
            assert (batch.view.keys == index).all()
            assert torch.equal(self.targets[index, ids], batch.labels)
            self.sealed.append(ids)
        self.cache = {}

    def checkpoint(self, model: Student, vector: list[float], grades: dict) -> dict:
        """Restore a fitted student and verify held-out grades within the complete domain."""
        params = torch.tensor(vector, dtype=torch.float64)
        model.install(params)
        assert torch.equal(model.vector(), params)
        cache_key = (model.arm, model.shared_memory, tuple(model.routes),
                     tuple(model.polarity or []), tuple(vector))
        if cache_key not in self.cache:
            out = torch.stack([model.evaluate(view)[0] for view in VIEWS])
            assert bool(torch.isfinite(out).all())
            good = (out > 0) == (self.targets > 0)
            exams = {key: scores(out[j, ix], self.targets[j, ix])
                     for j, (key, ix) in enumerate(zip(KEYS, self.sealed))}
            hits = good.sum(1).tolist()
            pairs = [pair_hits(correct, axes) for correct, axes in zip(good, self.axes)]
            common = model.routes[0] == model.routes[3]
            self.cache[cache_key] = (dict(hits=hits, pairs=pairs, common=common), exams)
        cell, exams = self.cache[cache_key]
        for key, test in grades.items():
            for field, value in test.items():
                err = abs(value - exams[key][field])
                assert err <= (1e-12 if field == "loss" else 0.), (key, field, err)
        return cell

    def audit(self, name: str, row: dict) -> list[dict]:
        """Replay discrete operations, loading the four-bias, weight and offset vector."""
        model = new_model(name)
        cells = []
        assert len(row["vectors"]) == len(row["grades"]) == len(row["decisions"])+1
        for t, (params, grades) in enumerate(zip(row["vectors"], row["grades"])):
            if t:
                receipt = row["decisions"][t-1]
                key = receipt["key"]
                assert receipt["prior_active"] == model.active
                op = receipt["operation"]
                if op != "reuse":
                    model = choices(model, key)[op]
                assert model.routes == receipt["routes"]
                assert model.polarity == receipt.get("polarity")
                model.active = model.routes[key]
            cells.append(self.checkpoint(model, params, grades))
        return cells


@torch.no_grad()
def run(seed: int) -> dict:
    """Evaluate all routes at post-prior checkpoint zero and after every published step."""
    torch.set_num_threads(1)
    data = study.stream(seed)
    cube = Cube(data)
    runs = {}
    for mode, arm, row in trajectories(seed, data):
        path = cube.audit("combined" if arm == "forced" else arm, row)
        runs.setdefault(mode, {})[arm] = dict(path=path, exam_joint=row["result"]["joint"],
                                               qualified=row["result"]["qualified"])
    print(seed, len(cube.cache), flush=True)
    return dict(seed=seed, rule=data["rule"], order=data["order"],
                evaluated_states=len(cube.cache), runs=runs)


def result(stream: dict, arm: str, run: dict) -> dict:
    """Domain criteria parallel the sealed exams, including retention after extra tutoring."""
    width = 8 if arm == "fixed_extra" else 4
    path, order = run["path"], stream["order"]
    assert len(path) == 8*width + 1 and run["qualified"]
    gaps = []
    for cell in path:
        for hits, pairs in zip(cell["hits"], cell["pairs"], strict=True):
            assert 0 <= hits <= N and len(pairs) == 2
            assert all(max(0, hits - PAIRS) <= v <= hits//2 for v in pairs)
        if cell["common"]:
            # floor(256 * errors / 4096) = errors // 16. Each step gains 16 pairs.
            ceiling = 1024 + 16*min(64, (N - cell["hits"][0])//16)
            gap = ceiling - max(cell["pairs"][3])
            assert gap >= 0, (stream["seed"], arm, cell, ceiling)
            gaps.append(gap)
    minima = [min(cell["hits"][i] for cell in path)/N for i in (0, 1)]
    qualified = all(min(path[0]["pairs"][i])/PAIRS >= .8 for i in (0, 1))
    kept = all(minima[i] >= max(.8, path[0]["hits"][i]/N - .05) for i in (0, 1))
    row = dict(checkpoints=len(path), common=len(gaps), min_gap=min(gaps, default=None),
               A_min=minima[0], B_min=minima[1], old_min=min(minima), retained=kept,
               qualified=qualified, exam_joint=run["exam_joint"])
    for key in "CD":
        k = KEYS.index(key)
        start = width*order.index(key)
        back = width*order.rindex(key)
        curve = [[v/PAIRS for v in cell["pairs"][k]] for cell in path]
        row[key] = {tag: curve[t] for tag, t in
                    (("entry", start), ("after16", start+1), ("after64", start+4),
                     ("return", back), ("final", -1))}
        row[key]["by64"] = any(min(axes) >= .8 for axes in curve[start:start+5])
    row["joint"] = qualified and kept and all(
        row[key]["by64"] and min(row[key]["return"]) >= .8 and min(row[key]["final"]) >= .8
        for key in "CD")
    return row


def group(rows: list[dict]) -> dict:
    """Use stream means and counts, never treat repeated snapshots as independent."""
    s = dict(streams=len(rows), checkpoints=sum(r["checkpoints"] for r in rows),
             common=sum(r["common"] for r in rows),
             min_gap_pairs=min((r["min_gap"] for r in rows if r["common"]), default=None))
    for field in ("A_min", "B_min", "old_min"):
        s[field] = mean(r[field] for r in rows)
    for field in ("retained", "qualified", "joint", "exam_joint"):
        s[field] = sum(r[field] for r in rows)
    s["both_joint"] = sum(r["joint"] and r["exam_joint"] for r in rows)
    for k in "CD":
        s[k] = dict(by64=sum(r[k]["by64"] for r in rows))
        for tag in ("entry", "after16", "after64", "return", "final"):
            pairs = [r[k][tag] for r in rows]
            s[k][tag] = dict(x=mean(p[0] for p in pairs), y=mean(p[1] for p in pairs),
                             lower=mean(min(p) for p in pairs),
                             passes=sum(min(p) >= .8 for p in pairs))
    return s


def summarize(records: list[dict]) -> dict:
    """Check all same-route bounds and summarize the stored four-key counts."""
    assert [s["seed"] for s in records] == list(review.SEEDS)
    collected, all_rows = defaultdict(lambda: defaultdict(list)), []
    override = defaultdict(list)
    for stream in records:
        assert set(stream["runs"]) == set(review.MODES + review.EXTRA)
        for mode, arms in stream["runs"].items():
            names = study.ARMS if mode == "complete" else (
                review.ARMS if mode in review.MODES else ("combined",))
            assert set(arms) - {"forced"} == set(names)
            for arm, run in arms.items():
                row = result(stream, arm, run)
                collected[mode][arm].append(row)
                all_rows.append(row)
            # Include every stream in the intervention contrast, using the baseline
            # trajectory if a fork was unnecessary or blocked. Count paths only once.
            override[mode].append(collected[mode]["forced" if "forced" in arms else "combined"][-1])
    assert all(len(rows) == len(records) for arms in collected.values()
               for arm, rows in arms.items() if arm != "forced")
    summary = {mode: {arm: group(rows) for arm, rows in arms.items()}
               for mode, arms in collected.items()}
    settings = dict(cube="4096 canonical words per key, ties negative, unit retention",
                    records="hits and pairs in A,B,C,D order. Pairs are x then y out of 2048.",
                    bound="both D axes checked against A on a common route only",
                    forced="actual eligible changed forks only, conditional subgroup",
                    forced_policy="all streams, actual fork or unchanged baseline when no fork",
                    paths=len(all_rows), checkpoints=sum(r["checkpoints"] for r in all_rows),
                    evaluated_states=sum(s["evaluated_states"] for s in records),
                    common=sum(r["common"] for r in all_rows),
                    checked_axes=2*sum(r["common"] for r in all_rows))
    return dict(settings=settings, summary=summary,
                forced_policy={mode: group(batch) for mode, batch in override.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for the audit")
    if args.summarize:
        records = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(run, review.SEEDS))
    report = summarize(records)
    if not args.summarize:
        packed = json.dumps(records, separators=(",", ":"), allow_nan=False).encode()
        ARCHIVE.write_bytes(gzip.compress(packed, compresslevel=6, mtime=0))
    (OUT / "go24_cube.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["settings"])
