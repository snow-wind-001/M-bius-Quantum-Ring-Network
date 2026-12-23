"""Replay fitted trajectories and audit all six-write unit-retention functions.

At the repository root: PYTHONPATH=. python3 docs/manuscript/artifact/cube_audit.py
In the review bundle use the corresponding path from the extraction root.
The --plot flag redraws the figure using an existing audit, without refitting.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from analysis.go22_verify import CONDITIONS, FOLLOW, LATE, SEEDS, SIGN_ARMS, STUDIES
from experiments import go22_functions as task
from mqr.studies.go22_ring import LINKED

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
D = torch.float64
E = torch.tensor([1., 0.] * 3, dtype=D) / math.sqrt(3)
SIGNS = torch.tensor(list(product((-1., 1.), repeat=12)), dtype=D)
X = SIGNS[::64, :6]
OLD = SIGNS[:, 1]
PROD = SIGNS[:, 5] * SIGNS[:, 6]
FEATURES = torch.cat((SIGNS, (SIGNS[:, :6, None] * SIGNS[:, None, 6:]).flatten(1),
                      torch.ones((4096, 1), dtype=D)), dim=1)
# x then y are already in canonical order. Ages are irrelevant for unit retention.
VIEW = task.View(SIGNS.reshape(-1, 2, 6).repeat(4, 1, 1),
                 torch.zeros((4 * 4096, 2, 6), dtype=torch.long),
                 torch.arange(4).repeat_interleave(4096))
EPS = 1e-12
TOL = 1e-8


def writes(theta: float) -> torch.Tensor:
    """Construct F_theta by recurrence, independently of the fitted batch basis."""
    planes = []
    for i in (1, 3, 5):
        phase = math.pi * i / 6 + theta
        s, c = math.sin(phase), math.cos(phase)
        planes.append(torch.tensor([[c, -s], [s, c]], dtype=D))
    rot = torch.block_diag(*planes)
    cols = [E]
    for _ in range(5):
        cols.append(rot @ cols[-1])
    return torch.stack(cols[::-1], dim=1)


F = writes(0.)
assert torch.allclose(F.T @ F, torch.eye(6, dtype=D), atol=1e-13, rtol=0)


def collapse(model: task.Student) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold every issued head, then mix and orient the four 49-coefficient scores."""
    folded = []
    for i, weights in enumerate(model.weights[:model.issued]):
        k = 0 if model.arm == "wide" or model.shared_memory else i
        if model.arm == "register":
            folded.append(weights)
        else:
            a, b = [F.T @ writes(t) for t in model.theta[k].tolist()]
            w = weights[12:].reshape(6, 6)
            folded.append(torch.cat((a.T @ weights[:6], b.T @ weights[6:12],
                                     (a.T @ w @ b).flatten())))
    heads = torch.stack(folded)
    scores = []
    for c, route in enumerate(model.routes):
        out = heads[route]
        if route != 0 and model.arm in LINKED:
            out = math.sin(model.link_angle)*heads[0] + math.cos(model.link_angle)*out
        p = model.polarity[c] if model.polarity is not None else 1
        scores.append(p * torch.cat((out, model.bias[c:c+1])))
    return heads, torch.stack(scores)


def minimum(coeff: torch.Tensor) -> torch.Tensor:
    """Minimize x_2 f_c(x,y) analytically over y for each of the 64 rows x."""
    a, d, W = coeff[:, :6], coeff[:, 6:12], coeff[:, 12:48].reshape(-1, 6, 6)
    intercept = (a @ X.T + coeff[:, -1, None]) * X[:, 1]
    return (intercept - (d[:, None, :] + X @ W).abs().sum(-1)).amin(1)


def pair_scores(good: torch.Tensor, axes: tuple[int, int]) -> list[float]:
    """The two endpoints differ only on the selected canonical axis."""
    tensor = good.reshape((2,)*12)
    return [float(tensor.all(dim=k).double().mean()) for k in axes]


def overlap(data: dict) -> dict:
    """Counts and row IDs by panel. ID = 4096*key + lexicographic sign index."""
    def ids(batch):
        v = batch.view
        idx = ((v.signs.flatten(1) > 0).long() @ (2 ** torch.arange(11, -1, -1)))
        return (4096 * v.keys + idx).tolist()
    parts = {"prior": data["prior"], "sealed": data["sealed"]}
    for label in ("windows", "panels"):
        parts[label] = [b for phase in data["stream"] for b in phase[label]]
    panels = {group: [ids(b) for b in lessons] for group, lessons in parts.items()}
    def rates(mod: int):
        groups = {g: [x % mod for b in batches for x in b] for g, batches in panels.items()}
        groups["teaching"] = groups["prior"] + groups["windows"]
        groups["exposed"] = groups["teaching"] + groups["panels"]
        counts = {k: len(set(v)) for k, v in groups.items()}
        for g in ("teaching", "exposed"):
            seen = set(groups[g])
            counts[g + "_match_rows"] = sum(x in seen for x in groups["sealed"])
            counts[g + "_match_unique"] = len(seen.intersection(groups["sealed"]))
        return counts
    return dict(seed=data["seed"], ids=panels, keyed=rates(16384), unkeyed=rates(4096))


def checkpoint(model: task.Student, bank: task.Guard, initial: tuple | None,
               opposite: bool, histogram: Counter) -> tuple[dict, tuple]:
    """Audit strict positivity on the actual model, using folded scores only as a check."""
    row = dict(routes=model.routes, polarity=model.polarity, issued=model.issued,
               theta=model.theta.tolist(), weights=model.weights.tolist(), bias=model.bias.tolist())
    if model.arm in ("decay", "compensated"):
        return row, None
    logits = model.evaluate(VIEW)[0].reshape(4, 4096)
    heads, coeff = collapse(model)
    folded = coeff @ FEATURES.T
    err = (logits - folded).abs()
    rates, numbers = err.unique(return_counts=True)
    histogram.update(dict(zip(rates.tolist(), numbers.tolist())))
    mx = int(err.argmax())
    delta = float(err.max())
    assert delta <= 1e-10
    row["fold"] = dict(
        max_error=delta, worst_key_input=mx, original=float(logits.flatten()[mx]),
        transformed=float(folded.flatten()[mx]), flips=int(((logits > 0) != (folded > 0)).sum()),
        near=int((logits.abs() <= EPS).sum()), tied=int((logits == 0).sum()),
        original_nnz=(model.weights[:model.issued].abs() > EPS).sum(1).tolist(),
        folded_nnz=(heads.abs() > EPS).sum(1).tolist())
    if initial is None:
        initial = (logits[:2].clone(), coeff[:2].clone())
    old = logits[:2]
    z = torch.cat((old, old - .35*initial[0]), dim=0)
    brute = (OLD * z).amin(1)
    fast = minimum(torch.cat((coeff[:2], coeff[:2] - .35*initial[1])))
    check_err = float((brute - fast).abs().max())
    assert check_err <= 1e-10
    old_error = ((old > 0) != (OLD > 0)).double().mean(1).tolist()
    row["old"] = dict(error=old_error, minimum=brute[:2].tolist(), slack=brute[2:].tolist(),
                      near_slack=(z[2:].abs() <= EPS).sum(1).tolist(),
                      violations=((OLD*z[2:]) < -TOL).sum(1).tolist(),
                      argmin=(OLD*z).argmin(1).tolist(), formula_error=check_err,
                      anchor=float(bank.slack(model).min()))
    # For opposite streams the actual D target is -x_2, varying along y_5 and x_2.
    # The score-order proposition concerns only the product D target.
    good = (logits[3] > 0) == ((-OLD if opposite else PROD) > 0)
    S = pair_scores(good, (10, 1) if opposite else (5, 6))
    row["D"] = dict(pair=S, error=1.-float(good.double().mean()), q=None, bound=None, gap=None)
    if not opposite and model.routes[0] == model.routes[3]:
        # Targets x_2 are balanced among 1024 common D quartets for either orientation.
        bound = min(1., .5 + 2*old_error[0])
        gap = [bound - s for s in S]
        assert min(gap) >= 0
        row["D"].update(q=.5, bound=bound, gap=gap)
    return row, initial


def refit(data: dict, stats: dict, name: str, cohort: int) -> dict:
    """Capture copies of all 33 reported learners. Exclude the final diagnostic calls."""
    manual = []
    original = task.report
    def observer(student, *args, **kwargs):
        if len(manual) < 33:
            manual.append(student.copy())
        return original(student, *args, **kwargs)
    with patch.object(task, "report", observer):
        replay, model, bank, _ = task.train(
            stats["arm"], data, balanced=cohort == 3 or (cohort == 2 and name != "original"),
            angle=math.pi / 4 if data["reverse"] else task.LINK,
            projection=name if name in ("initial", "output") else "current",
            polarity=cohort == 3 and name != "expand", shared_memory=name == "shared")
    for k, v in replay.items():
        assert k == "seconds" or v == stats[k], (data["seed"], name, k)
    assert len(manual) == len(replay["stages"]) == 33
    assert torch.equal(model.vector(), manual[-1].vector())
    rows, initial, histogram = [], None, Counter()
    for fitted in manual:
        row, initial = checkpoint(fitted, bank, initial, data["reverse"], histogram)
        rows.append(row)
    return dict(seed=data["seed"], order=data["order"], arm=stats["arm"], variant=name,
                shared=model.shared_memory, link=model.link_angle, cells=rows,
                error_histogram=sorted(histogram.items()))


def run_seed(seed: int) -> list[dict]:
    """Regenerate public inputs and match every saved training receipt before evaluation."""
    torch.set_num_threads(1)
    if seed in SEEDS:
        root, cohort, studies = task.OUT, 1, {"combination": task.ARMS}
    elif seed in FOLLOW:
        root, cohort, studies = task.OUT.parent / "go22_followup", 2, STUDIES
    else:
        root, cohort = task.OUT.parent / "go22_polarity", 3
        studies = {"opposite": SIGN_ARMS, "hybrid": (*SIGN_ARMS, *CONDITIONS)}
    runs = []
    for study, names in studies.items():
        data = task.prepare(seed, reverse=study == "opposite", hybrid=study == "hybrid")
        fname = f"inputs-{seed}.json" if cohort == 1 else f"{study}-input-{seed}.json"
        published = json.loads((root / fname).read_text())
        assert all(data[k] == v for k, v in published.items())
        group = dict(cohort=cohort, study=study, coverage=overlap(data), models=[])
        for name in names:
            path = f"train-{name}" if cohort == 1 else f"{study}-{name}"
            stats = json.loads((root / f"{path}-{seed}.json").read_text())
            group["models"].append(refit(data, stats if cohort == 1 else stats["train"], name, cohort))
        runs.append(group)
    return runs


def replay_all(workers: int) -> list[dict]:
    """Use at most four independent workers, each with a single math thread."""
    if not 1 <= workers <= 4:
        raise ValueError("workers must be in [1,4]")
    OUT.mkdir(parents=True, exist_ok=True)
    groups = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, chunk in enumerate(pool.map(run_seed, (*LATE, *FOLLOW, *SEEDS)), 1):
            groups.extend(chunk)
            print(f"{i}/48 seeds", flush=True)
    assert sum(len(g["models"]) for g in groups) == 544
    packed = json.dumps(groups, separators=(",", ":"), allow_nan=False).encode()
    (OUT / "cube_records.json.gz").write_bytes(gzip.compress(packed, compresslevel=6, mtime=0))
    return groups


def fold_summary(models: list[dict]) -> dict:
    """Nearest-rank quantiles on the actual pooled absolute logit errors."""
    hist = Counter()
    for model in models:
        hist.update(dict(model["error_histogram"]))
    count = sum(hist.values())
    assert count == len(models) * 33 * 4 * 4096
    quantiles = {}
    total = 0
    for err, n in sorted(hist.items()):
        total += n
        for q in (50, 95, 99, 100):
            if total * 100 >= q * count:
                quantiles.setdefault(f"p{q}", err)
    rows = [row for model in models for row in model["cells"]]
    max_model, max_t = max(((m, t) for m in models for t in range(33)),
                           key=lambda pair: pair[0]["cells"][pair[1]]["fold"]["max_error"])
    worst = max_model["cells"][max_t]["fold"]
    k, idx = divmod(worst["worst_key_input"], 4096)
    out = dict(runs=len(models), snapshots=len(rows), logits=count,
               error=quantiles, formula_max=max(r["old"]["formula_error"] for r in rows),
               worst=dict(seed=max_model["seed"], variant=max_model["variant"], arm=max_model["arm"],
                          study=max_model["study"], checkpoint=max_t, key="ABCD"[k],
                          signs=SIGNS[idx].int().tolist(), before=worst["original"], after=worst["transformed"]))
    for name in ("near", "tied", "flips"):
        out[name] = sum(r["fold"][name] for r in rows)
    out["heads"] = sum(len(r["fold"]["original_nnz"]) for r in rows)
    for name in ("original_nnz", "folded_nnz"):
        out[name] = sum(sum(r["fold"][name]) for r in rows)
    return out


def coverage_summary(groups: list[dict]) -> dict:
    """Pool counts within streams, never joining train from one seed to test from another."""
    out = {}
    for field in ("keyed", "unkeyed"):
        totals = Counter()
        for g in groups:
            totals.update(g["coverage"][field])
        n = len(groups)
        out[field] = dict(streams=n, counts=dict(totals), sealed_rows=n*512,
                          teaching_unique_fraction=totals["teaching"]/(640*n),
                          exposed_unique_fraction=totals["exposed"]/(1152*n),
                          sealed_unique_fraction=totals["sealed"]/(512*n),
                          teaching_overlap=totals["teaching_match_rows"]/(512*n),
                          exposed_overlap=totals["exposed_match_rows"]/(512*n))
    return out


def arm_summary(models: list[dict]) -> dict:
    """Treat each seed as one path. Dates refer to adaptation checkpoint 0 through 32."""
    n = len(models)
    assert n == 16
    all_rows = [r for m in models for r in m["cells"]]
    eligible = [r for r in all_rows if r["D"]["gap"] is not None]
    last = [m["cells"][-1] for m in models]
    def first(m, criterion):
        return next((t for t, r in enumerate(m["cells"]) if criterion(r["old"])), None)
    signals = {
        "anchor": lambda o: o["anchor"],
        "slack": lambda o: min(o["slack"]),
        "old_error": lambda o: mean(o["error"]),
        "worst_old_error": lambda o: max(o["error"]),
        "violation_rate": lambda o: sum(o["violations"]) / 8192,
    }
    curve = {key: [mean(fn(m["cells"][t]["old"]) for m in models)
                   for t in range(33)] for key, fn in signals.items()}
    risk = {}
    for name, predicate in (("anchor", lambda o: o["anchor"] < -TOL),
                            ("slack", lambda o: min(o["slack"]) < -TOL),
                            ("error", lambda o: max(o["error"]) > 0)):
        starts = [first(m, predicate) for m in models]
        risk[name] = dict(seeds=sum(t is not None for t in starts),
                          snapshots=sum(predicate(r["old"]) for r in all_rows),
                          first_by_seed=starts, final=sum(predicate(r["old"]) for r in last))
    exact = [m for m in models if m["cells"][-1]["D"]["gap"] is not None]
    return dict(
        fold=fold_summary(models), risk=risk, curves=curve,
        mean_old_min=mean(1-max(max(r["old"]["error"]) for r in m["cells"]) for m in models),
        near_slack=sum(sum(r["old"]["near_slack"]) for r in all_rows),
        uniform_final_A=mean(1-r["old"]["error"][0] for r in last),
        uniform_final_D=mean(1-r["D"]["error"] for r in last),
        uniform_final_pairs=[mean(r["D"]["pair"][axis] for r in last) for axis in (0, 1)],
        checked_bound=len(eligible), final_applicable=len(exact),
        min_gap=min((min(r["D"]["gap"]) for r in eligible), default=None),
        final_gap=([mean(m["cells"][-1]["D"]["gap"][j] for m in exact) for j in (0, 1)]
                   if exact else None),
    )


def summarize(groups: list[dict]) -> dict:
    """Per-cohort, per-arm summaries, with separate records for coordinate controls."""
    arms, cohorts, models = {}, {}, []
    for g in groups:
        label = f'{g["cohort"]}_{g["study"]}'
        cohorts.setdefault(label, []).append(g)
        for m in g["models"]:
            if "fold" in m["cells"][0]:
                model = dict(m, study=g["study"])
                models.append(model)
                arms.setdefault(f'{label}_{m["variant"]}', []).append(model)
    result = dict(
        settings=dict(trained=544, timed_controls_replayed_only=["decay", "compensated"],
                      shape="33 checkpoints x 4 canonical keys x 4096 lexicographic sign inputs",
                      strict_positive_decision=True, near_and_nnz_threshold=EPS,
                      slack_violation_tolerance=TOL,
                      keyed_row_id="4096*key + sign index with x_1 most significant, -1=0 and +1=1",
                      D_axes="product x6,y1 for combination and hybrid. opposite y5,x2 for target -x2.",
                      scalar_bound="Only product D with A and D using the same route, always q=1/2."),
        all=fold_summary(models),
        rotations=fold_summary([m for m in models if m["arm"] != "register"]),
        private=fold_summary([m for m in models if m["arm"] not in ("register", "wide")
                              and not m["shared"]]),
        coverage={k: coverage_summary(g) for k, g in cohorts.items()},
        arms={k: arm_summary(ms) for k, ms in arms.items()})
    result["scalar_checkpoints"] = sum(s["checked_bound"] for s in result["arms"].values())
    (OUT / "cube_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def plot(summary: dict) -> None:
    """Draw means of seed-level minima over stored anchors or the entire sign domain."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, mid, grid = "#1B2935", "#536270", "#CDD5DA"
    palette = (("free", "Unprotected", "#B04700", "s", "-"),
               ("veto", "Finite check only", "#007864", "D", (0, (2, 1.4))),
               ("initial", "Initial normals", "#695098", "^", (0, (4, 1.2))),
               ("current", "Current normals", "#006999", "o", "-"))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8.6, "text.color": ink, "axes.edgecolor": mid, "axes.linewidth": .55,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.color": ink,
        "ytick.color": ink, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.width": .55, "ytick.major.width": .55,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(170/25.4, 72/25.4))
    width, height = fig.get_size_inches() * 72
    curves = {m: summary["arms"]["2_opposite_" + m]["curves"] for m, *_ in palette}
    y0 = math.floor(2 * min(min(c[k]) for c in curves.values() for k in ("anchor","slack")))/2
    ticks = [i/2 for i in range(round(y0*2), 2)]
    for j, (key, title) in enumerate((("anchor", "(a)  Stored minimum slack"),
                                      ("slack", "(b)  Full minimum slack"),
                                      ("old_error", "(c)  Full old error (%)"))):
        left = 26 + j * 160
        ax = fig.add_axes([left/width, 33/height, 129/width, 123/height])
        fig.text((left + 61)/width, 167/height, title, size=9.4, weight="bold",
                 ha="center", va="center")
        ax.set(xlim=(-.5, 32.5), xticks=range(0, 33, 8),
               ylim=(y0-.04, .55) if j < 2 else (-2, 102),
               yticks=ticks if j < 2 else range(0, 101, 20))
        for phase in (0, 1, 3, 5):
            ax.axvspan(4*phase, 4*(phase+1), color="#F0F3F5", lw=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, lw=.45)
        ax.plot([0, 32], [0, 0], color=ink, lw=.65)
        for offset, (arm, name, color, marker, style) in enumerate(palette):
            ax.plot(range(33), [v*(100 if j == 2 else 1) for v in curves[arm][key]],
                    marker=marker, markevery=(offset, 4), ms=3.5, mew=.4, mec="white",
                    label=name, color=color, lw=1.1, linestyle=style)
    fig.legend(*ax.get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False,
               bbox_to_anchor=(.51, 1), fontsize=8.8, handlelength=2.3, columnspacing=1.8)
    fig.text(.51, .035, "Updates since initial training", color=ink, ha="center", va="center", size=9)
    dest = HERE.parent / "figures" if HERE.name == "artifact" else HERE / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest / "cube.pdf", metadata={k: None for k in
                ("Author", "Creator", "Producer", "CreationDate", "ModDate")})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summarize", action="store_true", help="Reuse saved snapshot records")
    parser.add_argument("--plot", action="store_true", help="Redraw only, from cube_summary.json")
    args = parser.parse_args()
    if args.plot:
        plot(json.loads((OUT / "cube_summary.json").read_text()))
    else:
        groups = (json.loads(gzip.decompress((OUT/"cube_records.json.gz").read_bytes()))
                  if args.summarize else replay_all(args.workers))
        summary = summarize(groups)
        print(summary["all"])
