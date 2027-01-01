"""E1b. Test planned second moments and structural decisions on new Go streams."""
from __future__ import annotations

import gzip
import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments import go23_expansion as study
from experiments import go24_review as review
from experiments.readout_go_correlations import correlate
from experiments.readout_go_summary import ORDERS, metrics, summarize

MODES = ("complete", "a", "b", "product")
SEEDS = tuple(range(34001, 34064, 2))
OUT = Path("analysis/results/readout_pairs")
PLAN = Path("analysis/readout_pairs_plan.md")


def assignment(a: list[int], b: list[int], seed: int, mode: str) -> list[list[int]]:
    """Partition eight contexts into two balanced batches. Hold rows 32–63 fixed."""
    assert len(a) == len(b) == 64
    groups = random.Random(f"pairs/{seed}").sample(range(8), 8)
    signs = {"a": a, "b": b, "product": [u * v for u, v in zip(a, b)]}
    index = [list(range(i, i + 16)) for i in range(0, 64, 16)]
    if mode != "complete":
        values = signs[mode]
        for j in range(2):
            index[j] = [i for k, g in enumerate(groups) for i in range(4*g, 4*g+4)
                        if (values[i] > 0) == ((k < 4) != bool(j))]
    assert sorted(index[0] + index[1]) == list(range(32))
    for win in index:
        assert len(win) == 16
        assert all(sum(a[i] == x and b[i] == y for i in win) == 4
                   for x in (-1, 1) for y in (-1, 1))
    return index


def expected(index: list[int], a: list[int], b: list[int]) -> float:
    """Expected squared nuisance correlations on a balanced 16-row window."""
    energy = 0
    for group in {i // 4 for i in index}:
        rows = [i for i in index if i // 4 == group]
        energy += 5*sum(a[i] for i in rows)**2 + 5*sum(b[i] for i in rows)**2
        energy += 35*sum(a[i]*b[i] for i in rows)**2
    return energy / len(index)**2


def run(seed: int) -> dict:
    """One physical stream shared by all schedules, with the same archive."""
    torch.set_num_threads(1)
    data = study.stream(seed)
    phase = data["order"].index("D")
    ix, iy = data["rule"][2:]
    base = data["stream"][phase]
    batch = study.Lesson.join(base["windows"])
    a = batch.view.signs[:, 0, ix].int().tolist()
    b = batch.view.signs[:, 1, iy].int().tolist()
    result = dict(seed=seed, order=data["order"], rule=data["rule"],
                  plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(), runs={})
    traces = {}
    for mode in MODES:
        idx = assignment(a, b, seed, mode)
        windows = [batch.select(ids) for ids in idx]
        phases = data["stream"].copy()
        phases[phase] = dict(base, windows=windows)
        variant = dict(data, stream=phases)
        assert all(w == dict(cells=[4]*4, positive=8) for w in review.composition(variant)["D"])
        first = windows[0]
        corr = correlate(first.view.signs, first.labels, ix, iy)
        corr["expected"] = expected(idx[0], a, b)
        fit = study.fit("combined", variant)
        traces[mode] = fit
        before = 4*phase
        assert fit["vectors"][:before+1] == traces["complete"]["vectors"][:before+1]
        assert fit["decisions"][:before] == traces["complete"]["decisions"][:before]
        result["runs"][mode] = dict(correlation=corr, index=idx, metrics=metrics(fit, data["order"]))
    archive = dict(**result, traces=traces, layouts=data["checked_layouts"])
    raw = json.dumps(archive, separators=(",", ":"), allow_nan=False).encode()
    (OUT / f"{seed}.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    return result


def aggregate(rows: list[dict]) -> dict:
    """Paired contrasts with balanced resampling within teaching order."""
    rng = np.random.default_rng(34117)
    picks = np.hstack([rng.choice([i for i, r in enumerate(rows) if r["order"] == order],
                                 size=(10000, len(rows)//2)) for order in ORDERS])
    summaries = {}
    for mode in MODES:
        runs = [row["runs"][mode] for row in rows]
        summary = summarize([r["metrics"] for r in runs])
        for key in ("energy", "count", "expected"):
            v = np.array([r["correlation"][key] for r in runs])
            summary[key] = [float(v.mean()), *np.quantile(v[picks].mean(1), [.025, .975]).tolist()]
        summaries[mode] = summary
    contrasts = {}
    for key in ("D_growth", "joint", "online", "retained", "D_by64"):
        differences = np.array([r["runs"]["product"]["metrics"][key] - 0.5 * sum(
            r["runs"][m]["metrics"][key] for m in ("a", "b")) for r in rows])
        contrasts[key] = [float(differences.mean()),
                          *np.quantile(differences[picks].mean(1), [.025, .975]).tolist()]
    return dict(summary=summaries, product_minus_axes=contrasts, records=rows)


def main() -> None:
    """Regenerate all planned traces and the summary."""
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = aggregate(list(pool.map(run, SEEDS)))
    OUT.with_suffix(".json").write_text(json.dumps(result, allow_nan=False) + "\n")
    for mode, s in result["summary"].items():
        print(mode, s["energy"], s["events"])
    print(result["product_minus_axes"])


if __name__ == "__main__":
    main()
