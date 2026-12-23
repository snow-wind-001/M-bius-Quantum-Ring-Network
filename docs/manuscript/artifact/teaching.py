"""A second, canonical-sign generator for delayed-feedback teaching ablations.

Run with python3 teaching.py. See results/teaching_plan.md for the frozen design.
All predictions use the exact zero-offset synthesized coordinates. The experiment
bypasses the board generator and has no access to task labels during inference.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = (HERE.parent if HERE.name == "artifact" else HERE) / "figures"
SEEDS = range(21001, 21033)
ORDERS = ("CDACBDBA", "DCBDACAB")
REGIMES = ("complete", "split", "iid")
ARMS = ("full", "minus", "aligned", "shifted", "single", "mlp", "corr")
CELLS = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
NAMES = ("accuracy", "axis_x", "axis_y", "quartet")


def cube(bits: int) -> np.ndarray:
    """All ordered sign vectors, first column the most significant bit."""
    a = np.arange(1 << bits)[:, None] >> np.arange(bits-1, -1, -1)
    return (2 * (a & 1) - 1).astype(float)


NUISANCE = cube(10)


def rows(context: np.ndarray, cells: np.ndarray, axes: tuple[int, int]) -> np.ndarray:
    """Install cells in two coordinates, filling the rest from the ten-bit context."""
    data = np.empty((len(context), 12))
    data[:, axes] = CELLS[cells]
    data[:, [k for k in range(12) if k not in axes]] = NUISANCE[context]
    return data


def quartets(context: np.ndarray, axes: tuple[int, int]) -> np.ndarray:
    """Expand each nuisance assignment into a full four-cell table."""
    return rows(np.repeat(context, 4), np.tile(np.arange(4), len(context)), axes)


def encode(signs: np.ndarray) -> list[int]:
    """Convert a sign panel into row identifiers in the 4096-point cube."""
    return ((signs > 0) @ (1 << np.arange(11, -1, -1))).tolist()


def phase_data(rng, pool: np.ndarray, axes: tuple[int, int]) -> dict[str, np.ndarray]:
    """Match the two structured schedules exactly over all four windows."""
    full = quartets(rng.choice(pool, 16, replace=False), axes)
    complete = np.stack([rng.permutation(batch) for batch in full.reshape(4, 16, 12)])
    visits = np.stack([rng.permutation(4) for _ in range(16)]) + 4 * np.arange(16)[:, None]
    split = np.stack([rng.permutation(full[idx]) for idx in visits.T])
    iid = rows(rng.choice(pool, 64), rng.integers(4, size=64), axes).reshape(4, 16, 12)
    assert sorted(encode(complete.reshape(-1, 12))) == sorted(encode(split.reshape(-1, 12)))
    for regime, data in (("complete", complete), ("split", split)):
        for win in data:
            nuisance = np.delete(win, axes, axis=1)
            assert len(set(map(tuple, nuisance))) == (4 if regime == "complete" else 16)
    return dict(complete=complete, split=split, iid=iid)


def generate(seed: int) -> dict:
    """Supply interventions and label functions separately. No learner sees the axes."""
    rng = np.random.default_rng(seed)
    i, k = map(int, rng.choice(6, 2, replace=False))
    j, l = map(int, rng.choice(6, 2, replace=False) + 6)
    old, new = (k, l), (i, j)
    key = str(rng.choice(list("CD")))
    singleton = "D" if key == "C" else "C"
    rules = {"A": (1, [k]), "B": (1, [k]), key: (int(rng.choice([-1, 1])), [i, j]),
             singleton: (int(rng.choice([-1, 1])), [int(rng.choice(new))])}
    pools = [rng.permutation(1024) for _ in range(2)]
    panels = [quartets(pool[:128], pair) for pool, pair in zip(pools, (old, new))]
    test = dict(A=panels[0], B=panels[0], C=panels[1], D=panels[1])
    prior = [phase_data(rng, pools[0][128:], old)["complete"] for _ in range(2)]
    prior = [win for half in prior for win in half]
    order = ORDERS[(seed - 1) % 2]
    streams = {r: [] for r in REGIMES}
    for c in order:
        novel = c in "CD"
        data = phase_data(rng, pools[int(novel)][128:], new if novel else old)
        for r in REGIMES:
            streams[r].extend((c, w) for w in data[r if novel else "complete"])
    sets = {c: set(encode(v)) for c, v in test.items()}
    for stream in streams.values():
        for c, w in [("A", w) for w in prior] + stream:
            assert not sets[c].intersection(encode(w))
    perm = rng.permutation(6) + 6
    h = int(np.flatnonzero(perm == j)[0])
    perm[i], perm[h] = int(perm[h]), int(perm[i])
    all_products = [(u, v) for u in range(6) for v in range(6, 12)]
    masks = dict(full=all_products, minus=[p for p in all_products if p != new],
                 aligned=list(enumerate(perm.tolist())),
                 shifted=list(enumerate(np.roll(perm, 1).tolist())), single=[],
                 corr=all_products, mlp=[])
    assert new in masks["aligned"] and new not in masks["shifted"]
    return dict(seed=seed, order=order, rules=rules, product=key, singleton=singleton,
                axes=[old, new], masks=masks, prior=prior, streams=streams, test=test)


def target(x: np.ndarray, rule: tuple[int, list[int]]) -> np.ndarray:
    sign, address = rule
    return sign * x[:, address].prod(axis=1)


def design(x: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Append the selected products to the 12 synthesized singleton features."""
    if not pairs:
        return x
    a, b = zip(*pairs)
    return np.column_stack((x, x[:, a] * x[:, b]))


class Readout:
    """A linear, cumulative-correlation or 16-hidden-unit ReLU response."""

    def __init__(self, arm: str, size: int, rng):
        self.arm = arm
        self.bias = 0.
        self.w = np.zeros(16 if arm == "mlp" else size)
        if arm == "mlp":
            self.hidden = rng.normal(0., (2 / size)**.5, (size, 16))
            self.offset = np.zeros(16)

    def score(self, x: np.ndarray) -> np.ndarray:
        if self.arm == "corr":
            index = int(np.argmax(abs(self.w)))
            return x[:, index] * np.sign(self.w[index])
        if self.arm == "mlp":
            x = np.maximum(x @ self.hidden + self.offset, 0.)
        return x @ self.w + self.bias

    def learn(self, x: np.ndarray, y: np.ndarray) -> None:
        if self.arm == "corr":
            self.w += x.T @ y
            return
        error = np.clip(self.score(x) - y, -2., 2.) / len(y)
        if self.arm == "mlp":
            hidden = np.maximum(x @ self.hidden + self.offset, 0.)
            back = error[:, None] * self.w * (hidden > 0.)
            self.hidden -= .05 * x.T @ back
            self.offset -= .05 * back.sum(axis=0)
            self.w -= .05 * hidden.T @ error
            self.bias -= .05 * error.sum()
            return
        z = self.w - .48 * x.T @ error
        self.w = np.sign(z) * np.maximum(abs(z) - .48 * .32, 0.)
        self.bias -= .072 * error.sum()


def metrics(scores: np.ndarray, y: np.ndarray) -> list[float]:
    """Give accuracy, axis-wise both-correct fractions, and all-four fraction."""
    ok = ((scores > 0) == (y > 0)).reshape(-1, 2, 2)
    return [float(value.mean()) for value in (ok, ok.all(1), ok.all(2), ok.all((1, 2)))]


def bits(values: np.ndarray) -> str:
    return "".join("1" if value > 0 else "0" for value in values)


def study(data: dict, arm: str, regime: str) -> dict:
    """One fixed-route stream with two counterfactual first-window scores."""
    masks, rule, order = data["masks"][arm], data["rules"], data["order"]
    rng = np.random.default_rng(100000 + data["seed"])
    model = {c: Readout(arm, 12 + len(masks), rng) for c in "ACD"}
    model["B"] = model["A"]
    panels = {c: (design(data["test"][c], masks), target(data["test"][c], rule[c]))
              for c in "ACD"}

    def measure(c: str) -> list[float]:
        x, y = panels[c]
        return metrics(model[c].score(x), y)

    for x in data["prior"]:
        model["A"].learn(design(x, masks), target(x, rule["A"]))

    previous = measure("A")
    old = [previous[0]]
    old_initial_pair = min(previous[1:3])
    known, raw, alternative = set("AB"), [], {}
    hits, old_default = [], []
    curves = dict(C=[], D=[])
    for t, (c, x) in enumerate(data["streams"][regime]):
        inputs = design(x, masks)
        if c in known:
            pre = transfer = model[c].score(inputs)
        else:
            pre = np.ones(len(inputs))
            transfer = model["A"].score(inputs)
            alternative[c] = bits(transfer)
        raw.append(bits(pre))
        y = target(x, rule[c])
        hits.append(int(((pre > 0) == (y > 0)).sum()))
        old_default.append(int(((transfer > 0) == (y > 0)).sum()))
        model[c].learn(inputs, y)
        known.add(c)
        if c in "AB":
            old.append(measure("A")[0])
        else:
            old.append(old[-1])
            curves[c].append(measure(c))
        assert len(old) == t + 2
    assert len(old) == 33 and all(len(track) == 8 for track in curves.values())
    result = dict(seed=data["seed"], order=order, arm=arm, regime=regime,
                  product_key=data["product"], constant_hits=sum(hits),
                  old_hits=sum(old_default), old_min=min(old), old_start=old[0], old_end=old[-1],
                  old_qualified=old_initial_pair >= .8, old_held=min(old) >= max(.8, old[0]-.05),
                  old_curve=old, old_initial_pair=old_initial_pair, pre=raw, first_old=alternative)
    for kind in ("singleton", "product"):
        c = data[kind]
        track = curves[c]
        t0 = order.index(c)*4
        pair = [min(a[1:3]) for a in track]
        first = next((16 * (n+1) for n, v in enumerate(pair[:4]) if v >= .8), None)
        # Untouched heads do not change between first exposure and return.
        result[kind] = dict(key=c, hits0=hits[t0], old0=old_default[t0], scores=track,
                            first=first, passed=first is not None, at16=pair[0],
                            at64=pair[3], final=pair[-1], return_pass=pair[3] >= .8,
                            success=first is not None and min(pair[3], pair[-1]) >= .8)
    result["joint"] = all((result["old_qualified"], result["old_held"],
                           result["singleton"]["success"], result["product"]["success"]))
    return result


def inputs(data: dict) -> dict:
    """Archive the exact teaching and test streams used by all readouts of this seed."""
    def pack(c, x):
        return [c, encode(x), bits(target(x, data["rules"][c]))]
    return {**{name: data[name] for name in ("seed", "order", "rules", "axes", "masks")},
            "prior": [pack("A", x) for x in data["prior"]],
            "test": {c: pack(c, x) for c, x in data["test"].items()},
            "stream": {r: [pack(c, x) for c, x in s] for r, s in data["streams"].items()}}


def summarize(runs: list[dict]) -> dict:
    """Descriptive paired seed intervals, stratified by the two counterbalanced orders."""
    lookup = {(r["regime"], r["arm"], r["seed"]): r for r in runs}
    rng = np.random.default_rng(21473)
    indices = np.hstack([rng.choice(np.arange(first, 32, 2), (10000, 16)) for first in (0, 1)])

    def describe(values: np.ndarray) -> dict:
        interval = np.quantile(values[indices].mean(1), [.025, .975])
        return dict(mean=values.mean(), lo=interval[0], hi=interval[1],
                    by_order=[values[r::2].mean() for r in (0, 1)])

    out = {"conditions": {}, "contrasts": {}}
    scores = {}
    for regime in REGIMES:
        out["conditions"][regime] = {}
        for arm in ARMS:
            rows = [lookup[regime, arm, s] for s in SEEDS]
            assert [r["order"] for r in rows] == list(ORDERS)*16
            estimates = {field: describe(np.array([r[field] for r in rows]))
                         for field in ("joint", "constant_hits", "old_hits", "old_qualified",
                                       "old_held", "old_start", "old_end", "old_min")}
            for kind in ("product", "singleton"):
                cases = [r[kind] for r in rows]
                estimates[kind] = {field: describe(np.array([r[field] for r in cases]))
                                   for field in ("at16", "at64", "final", "hits0", "old0",
                                                 "passed", "return_pass", "success")}
                estimates[kind]["first_counts"] = {
                    str(t): sum(r["first"] == t for r in cases) for t in (16, 32, 48, 64, None)
                }
                values = np.array([r["scores"] for r in cases])
                estimates[kind]["average_curve"] = values.mean(0).tolist()
                estimates[kind]["min_pair_curve"] = values[:, :, 1:3].min(2).mean(0).tolist()
            scores[regime, arm] = np.array([r["product"]["at16"] for r in rows])
            out["conditions"][regime][arm] = estimates
    for regime in REGIMES:
        out["contrasts"][regime+"_aligned_minus_shifted"] = describe(
            scores[regime, "aligned"] - scores[regime, "shifted"])
        if regime != "complete":
            out["contrasts"]["full_complete_minus_"+regime] = describe(
                scores["complete", "full"] - scores[regime, "full"])
    return out


def run() -> None:
    """Fit 672 paired readout streams. No model receives test labels."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    experiments, records = [], []
    for seed in SEEDS:
        data = generate(seed)
        experiments.append(inputs(data))
        for regime in REGIMES:
            for arm in ARMS:
                rec = study(data, arm, regime)
                for pred, (_, _, y) in zip(rec["pre"], experiments[-1]["stream"][regime]):
                    assert len(pred) == len(y) == 16
                records.append(rec)
    assert len(records) == 32 * 3 * 7
    aggregated = summarize(records)
    for name, content in (("streams", experiments), ("runs", records), ("summary", aggregated)):
        with (RESULTS / ("teaching_" + name + ".json")).open("w") as f:
            json.dump(content, f, allow_nan=False, indent=2 if name == "summary" else None,
                      separators=(",", ":"))
            f.write("\n")
    print("Seed means. Product pair scores use the worse axis within each seed.")
    print("stream method at16 before_return attained_n joint_n average_hits min_old")
    for regime, arms in aggregated["conditions"].items():
        for arm, item in arms.items():
            prod = item["product"]
            print(regime, arm, round(prod["at16"]["mean"], 4), round(prod["at64"]["mean"], 4),
                  int(prod["passed"]["mean"] * 32), int(item["joint"]["mean"] * 32),
                  item["constant_hits"]["mean"], round(item["old_min"]["mean"], 4))
    print(json.dumps(aggregated["contrasts"], indent=2))
    plot(aggregated)


def plot(summary: dict) -> None:
    """Plot the worse-axis seed statistic and the full response's initial learning curve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, mid, grid = "#182636", "#506475", "#D6E0E6"
    styles = [("Complete", "#006999", "o"), ("Split", "#B04700", "s"),
              ("IID", "#7653A0", "^")]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8.7, "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": mid,
        "axes.linewidth": .55, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": ink, "ytick.color": ink, "xtick.major.size": 2.1,
        "ytick.major.size": 2.1, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "xtick.major.width": .55, "ytick.major.width": .55, "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(170 / 25.4, 83 / 25.4))
    fw, fh = fig.get_size_inches() * 72
    a = fig.add_axes([85 / fw, 32 / fh, 150 / fw, 158 / fh])
    b = fig.add_axes([303 / fw, 32 / fh, 171 / fw, 158 / fh])
    for x, title in [(5, "(a)  Product query after 16 labels"), (264, "(b)  Full dictionary by update")]:
        fig.text(x / fw, 224 / fh, title, size=9.7, weight="bold", ha="left", va="center")
    labels = ["Full (48)", "Target out (47)", "Aligned (18)", "Shifted (18)",
              "Linear (12)", "ReLU (16 units)", "Correlation (48)"]
    a.set(xlim=(-4, 104), ylim=(-.52, 6.52), xticks=[0, 25, 50, 75, 100],
          yticks=np.arange(6, -1, -1), xlabel="Worse-axis pair score (%)")
    a.set_yticklabels(labels)
    a.tick_params(axis="y", length=0, pad=6)
    a.grid(axis="x", color=grid, lw=.5)
    for y in range(6):
        a.plot([-4, 104], [y+.5, y+.5], color=grid, lw=.44)
    a.spines["left"].set_visible(False)
    b.set(xlim=(11, 69), ylim=(78.5, 102), xticks=[16, 32, 48, 64], yticks=[80, 85, 90, 95, 100],
          xlabel="Product labels received", ylabel="Worse-axis pair score (%)")
    b.set_axisbelow(True)
    b.grid(axis="y", color=grid, lw=.5)
    b.plot([11, 69], [80, 80], color=mid, lw=.65, linestyle=(0, (4, 3)))
    for index, (regime, (name, color, marker)) in enumerate(zip(REGIMES, styles)):
        rows = summary["conditions"][regime]
        for k, arm in enumerate(ARMS):
            rates = rows[arm]["product"]["at16"]
            y = 6 - k + (1-index)*.235
            a.plot([rates["lo"]*100, rates["hi"]*100], [y, y], lw=1.1, color=color)
            a.scatter([rates["mean"]*100], [y], s=15, lw=.38, ec="white", color=color,
                      marker=marker, label=name if k == 0 else None, zorder=3)
        prod = rows["full"]["product"]
        curve = np.array(prod["min_pair_curve"][:4]) * 100
        assert (curve[1:] == 100).all()
        b.plot([16, 32], curve[:2], color=color, lw=1.15)
        b.scatter([16], curve[:1], marker=marker, s=21, color=color, zorder=4)
        b.text(19, curve[0] + (.75 if index == 0 else -1.15), "%.1f" % curve[0],
               va="center", ha="left", color=color, weight="bold")
    b.plot([32, 48, 64], [100] * 3, lw=1.15, marker="o", ms=4, color=ink, zorder=5)
    b.text(49.5, 96.0, "All schedules\nreach 100%", ha="center", va="center", color=ink)
    b.text(66, 81.3, "80% criterion", ha="right", va="center", color=mid)
    fig.legend(*a.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, 206 / fh),
               ncol=3, handlelength=1.0, frameon=False, handletextpad=.3, columnspacing=2.)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "teaching.pdf", metadata={k: None for k in
                ("Author", "Creator", "Producer", "CreationDate", "ModDate")})
    plt.close(fig)


if __name__ == "__main__":
    run()
