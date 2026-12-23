"""Reconstruct manuscript statistics with the Python standard library and no checkpoints.

Run from the repository root with python3 path/to/audit_paper.py. By default the
report is written next to this file. Uses archived scores and prediction logs,
not model reruns. All comparisons pair data seeds within a single cohort and task.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import comb, isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("analysis/results")
# The final two hybrid controls are post-hoc. The common reference arm is counted once.
STUDIES = (
    ("I", 10201, "combination", "go22", "go22_summary",
     "free veto guard wide fixed pool naive dynamic linked decay compensated register mixed_free mixed_veto mixed"),
    ("II", 10301, "combination", "go22_followup", "go22_followup", "original free veto current adaptive"),
    ("II", 10301, "opposite", "go22_followup", "go22_followup", "free veto initial output current adaptive"),
    ("III", 10401, "opposite", "go22_polarity", "go22_polarity", "expand sign combined"),
    ("III", 10401, "hybrid", "go22_polarity", "go22_polarity", "expand sign combined shared isolated"),
)
CONTRASTS = {
    "I_combination": (("dynamic", "guard"), ("dynamic", "fixed"), ("dynamic", "wide"),
                       ("mixed", "mixed_free"), ("mixed", "mixed_veto"), ("fixed", "decay")),
    "II_combination": (("current", "original"), ("current", "free"), ("current", "veto")),
    "II_opposite": tuple(("current", arm) for arm in ("free", "veto", "initial", "output", "adaptive")),
    "III_opposite": (("combined", "expand"), ("combined", "sign")),
    "III_hybrid": tuple(("combined", arm) for arm in ("expand", "sign", "shared", "isolated")),
}
T_975_DF15 = 2.131449545559323
SUMS = {"qualified", "joint", "retained", "attempts", "accepted", "active", "projected_accepted",
        "violation_windows", "failed_kkt", "shadow_attempts", "returned", "after16",
        "moves_different", "flip", "growth", "wake", "sleep", "old_resets"}
CONTINUOUS = ("prequential", "old_worst", "final_new")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def paired_t_pp(delta: list[float]) -> list[float]:
    """Difference in percentage points, then endpoints. Descriptive paired t interval."""
    assert len(delta) == 16
    half = 100 * T_975_DF15 * stdev(delta) / sqrt(len(delta))
    center = 100 * mean(delta)
    return [center, center - half, center + half]


def exact_binary(left: list[bool], right: list[bool]) -> dict:
    """Two-sided exact McNemar test, conditional on discordant seed pairs."""
    counts = Counter(zip(left, right, strict=True))
    a, b = counts[True, False], counts[False, True]
    n = a + b
    # Under the matched null the sign of each discordance is an independent fair coin.
    p = min(1, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2**n)
    return dict(both=counts[True, True], left_only=a, right_only=b, neither=counts[False, False],
                n_discordant=n, exact_two_sided_p=p if n else None,
                difference_pp=100 * (a - b) / len(left))


def compare(left: list[dict], right: list[dict]) -> dict:
    pairs = list(zip(left, right, strict=True))
    assert len(pairs) == 16 and all((a["seed"], a["order"]) == (b["seed"], b["order"]) for a, b in pairs)
    result = {k: paired_t_pp([a[k] - b[k] for a, b in pairs]) for k in CONTINUOUS}
    result["joint"] = exact_binary([a["joint"] for a in left], [b["joint"] for b in right])
    return result


def arena(raw: dict, starts: list, teach: list[bool], mode: str) -> dict:
    block = raw[mode]
    counts = Counter()
    paid_queries = set()
    assert len(block["record"]["games"]) == 16
    for i, game in enumerate(block["record"]["games"]):
        ix, moves = game["opening"], game["moves"]
        assert ix == i // 2 and game["color"] == (1 if i % 2 == 0 else -1)
        assert moves[:56] == starts[ix] and moves[-2:] == [100, 100]
        assert game["win"] == (game["margin"] > 0)
        counts.update(plies=len(moves), forced=len(moves) > 200, wins=game["win"])
        for d in game["decisions"]:
            hit = d["pick"] == d["label"]
            assert d["paid"] == (mode == "live" and teach[ix])
            counts.update(hits=hit, total=1, sealed_hits=hit and not teach[ix],
                          sealed_total=not teach[ix], feedback=d["paid"])
            if d["paid"]:
                paid_queries.add((ix, d["key"]))
    counts.update(accepted=sum(s["accepted"] for s in block["steps"]), attempts=len(block["steps"]),
                  pending=counts["feedback"] % 16, unique_feedback=len(paid_queries))
    assert counts["feedback"] // 16 == counts["attempts"]
    assert counts == block["summary"]
    return dict(counts)


def training(tr: dict) -> dict:
    windows, stages = tr["receipts"], tr["stages"]
    assert len(stages) == 33 and len(windows) == 32 and len(tr["warm"]) == 8
    assert tr["order"] == ("CDACBDBA" if tr["seed"] % 4 == 1 else "DCBDACAB")
    by_key = Counter()
    steps, peaks, archived = [], [], set()
    counts = Counter()
    # Each item has 12 float64 signs, 12 int64 ages, one int64 key and one float64 label.
    old_store = 32 * 208 + len(tr["floors"]) * 216
    for i, r in enumerate(windows):
        k = tr["order"][i // 4]
        assert r["key"] == "ABCD".index(k) and len(r["labels"]) == 16
        assert r["labels"] == r["labels"][:4] * 4 and sum(r["labels"]) == 8
        for name, pre in r["pre"].items():
            # Use the predictions of the deployed incumbent, never the post-label winner.
            correct = sum(y == z for y, z in zip(pre, r["labels"], strict=True))
            s = r["steps"][name]
            assert correct == s["step"]["correct"] and s["step"]["replay"] == 4
            assert len(s.get("scores", [])) == (4 if i % 4 == 0 else 0)
            if name == "reuse":
                by_key[k] += correct
        op = r["operation"]
        chosen = r["steps"][op]
        if op != "reuse":
            assert i % 4 == 0 and chosen["feasible"] and all(chosen["checks"].values())
        steps.append(chosen["step"])
        counts.update(terms=r["terms"], shadow_attempts=len(r["pre"]) - 1,
                      flip=op == "flip", growth=r["new"], wake=r["wake"], sleep=r["sleep"])
        peaks.append(r["peak"] + old_store + 8 * 208 * len(archived))
        if i % 4 == 3 and k in "CD" and tr["arm"] in ("linked", "pool", "dynamic"):
            archived.add(k)

    def passes(t: int, key: str) -> bool:
        # Each of the two within-quartet pairing schemes has 64 scored pairs.
        s = stages[t][key]
        return s["both_0"] * 64 >= 52 and s["both_1"] * 64 >= 52

    for stage in stages:
        for g in stage.values():
            assert g["accuracy"] * 128 == g["hits"]
            assert (g["quartet"] * 32).is_integer()
            assert all((g[axis] * 64).is_integer() for axis in ("both_0", "both_1"))
    qualified = len(tr["floors"]) == 16 and all(passes(0, k) for k in "AB")
    held = all(x[k]["hits"] >= 103 and stages[0][k]["hits"] - x[k]["hits"] <= 6
               for x in stages for k in "AB")
    first, returned = {}, {}
    for k in "CD":
        start = 4 * tr["order"].index(k)
        first[k] = next((16 * i for i in range(5) if passes(start + i, k)), None)
        returned[k] = passes(4 * tr["order"].rindex(k), k)
    joint = (qualified and held and all(t is not None for t in first.values())
             and all(returned.values()) and all(passes(-1, k) for k in "CD"))
    if tr["arm"] not in ("free", "mixed_free"):
        assert all(t["violations"] == 0 and t["slack"] >= -1e-8 for t in steps)
    return dict(seed=tr["seed"], order=tr["order"], qualified=qualified, retained=held, joint=joint,
                first=first, after16=list(first.values()).count(16), returned=sum(returned.values()),
                final_new=mean(stages[-1][k]["quartet"] for k in "CD"),
                old_worst=min(x[k]["accuracy"] for x in stages for k in "AB"),
                old_final=mean(stages[-1][k]["accuracy"] for k in "AB"),
                incumbent_correct=dict(by_key), prequential=sum(by_key.values()) / 512,
                active=sum(t["projected"] for t in steps),
                projected_accepted=sum(t["projected"] and t["accepted"] for t in steps),
                violation_windows=sum(bool(t["violations"]) for t in steps),
                failed_kkt=sum(not t["converged"] for t in steps),
                attempts=len(steps), accepted=sum(t["accepted"] for t in steps),
                step_sum=sum(t["step"] for t in steps),
                slots=tr["issued"], parameters=tr["parameters"], nominal_peak_bytes=max(peaks),
                **counts)


def aggregate(rows: list[dict]) -> dict:
    assert len(rows) == 16
    result = {k: (sum if k in SUMS else mean)(x[k] for x in rows)
              for k, v in rows[0].items() if isinstance(v, (int, float)) and k != "seed"}
    for m in ("live", "frozen"):
        result[m] = {k: sum(x[m][k] for x in rows) for k in rows[0][m]}
    result["by_order"] = {}
    for order in ("CDACBDBA", "DCBDACAB"):
        sub = [r for r in rows if r["order"] == order]
        assert len(sub) == 8
        result["by_order"][order] = dict(joint=sum(r["joint"] for r in sub),
                                          prequential=mean(r["prequential"] for r in sub))
    return result


def check_reference(row: dict, reference: dict, primary: bool) -> None:
    keys = ["qualified", "retained", "joint", "active", "accepted", "violation_windows",
            "failed_kkt", "terms", "shadow_attempts", "slots", "prequential", "old_worst",
            "old_final", "final_new", "step_sum"]
    keys += [] if primary else ["returned", "after16"]
    for k in keys:
        name = {"active": "projected", "final_new": "end_new"}.get(k, k) if primary else k
        assert isclose(row[k], reference[name], abs_tol=1e-10), (k, row[k], reference[name])
    for m in ("live", "frozen"):
        assert row[m] == reference[m]


def audit() -> dict:
    totals, layouts, starts, report = Counter(), set(), set(), {}
    extra = read(ROOT / "go22_shared.json")
    for cohort, base, study, folder, summary, arms in STUDIES:
        root = ROOT / folder
        source = read(ROOT / (summary + ".json"))
        primary = cohort == "I"
        if not primary:
            source = source[study]
        rows = {a: [] for a in arms.split()}
        group = cohort + "_" + study
        for seed in range(base, base + 32, 2):
            data = read(root / (f"inputs-{seed}.json" if primary else f"{study}-input-{seed}.json"))
            assert data["seed"] == seed and len(set(data["layouts"])) == len(data["layouts"]) == 424
            layouts.update(data["layouts"])
            starts.update(tuple(t) for t in data["starts"])
            for a in rows:
                if primary:
                    tr = read(root / f"train-{a}-{seed}.json")
                    raw = read(root / f"games-{a}-{seed}.json")
                    assert tr["arm"] == a == raw["arm"]
                else:
                    raw = read(root / f"{study}-{a}-{seed}.json")
                    tr = raw["train"]
                    assert tr["variant"] == a and tr["study"] == study
                assert tr["seed"] == seed and tr["order"] == data["order"]
                row = training(tr)
                for m in ("live", "frozen"):
                    row[m] = arena(raw, data["starts"], data["teach"], m)
                    totals.update(games=16, plies=row[m]["plies"], forced=row[m]["forced"])
                row["moves_different"] = sum(x["moves"] != y["moves"] for x, y in zip(
                    raw["live"]["record"]["games"], raw["frozen"]["record"]["games"], strict=True))
                archive = extra if a in ("shared", "isolated") else source
                ref = archive["per_seed"][a][len(rows[a])]
                assert ref["seed"] == seed
                check_reference(row, ref, primary)
                rows[a].append(row)
                totals.update(training_runs=1, windows=len(tr["receipts"]))
        averages = {a: aggregate(rs) for a, rs in rows.items()}
        for a, row in averages.items():
            archive = extra if a in ("shared", "isolated") else source
            check_reference(row, archive["by_arm"][a], primary)
        contrasts = {f"{a}_minus_{b}": compare(rows[a], rows[b]) for a, b in CONTRASTS[group]}
        report[group] = dict(arms=averages, paired=contrasts)
        if group in ("III_hybrid", "II_opposite"):
            report[group]["per_seed"] = rows
    totals.update(unique_layouts=len(layouts), unique_opening_histories=len(starts))
    verified = read(ROOT / "go22_verified.json")
    assert all(totals[k] == v for k, v in verified.items() if k != "repeated_games")
    return dict(
        methods=dict(
            unit="Data seed, 16 per study. eight seeds per one of two fixed orders.",
            comparison="Left minus right within the same study. Shared and isolated are post-hoc.",
            continuous="Percentage point differences and descriptive 95% t endpoints, df=15.",
            joint="Exploratory two-sided exact McNemar. Null if no discordant pairs. No multiplicity adjustment.",
            rates="Raw rates are fractions. Counts are totals except parameters, slots, terms, "
                  "nominal_peak_bytes and step_sum, which are means per student.",
            memory="Logical tensor accounting, not RSS. Excludes temporaries, saved stale gradients and runtime.",
            scope="Recounts prediction traces and recorded metrics. Model and rules replay are separate checks.",
        ),
        totals=totals, studies=report,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This audit requires Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("paper_audit.json"))
    result = audit()
    parser.parse_args().output.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                      allow_nan=False) + "\n", encoding="utf8")
    print(result["totals"])
