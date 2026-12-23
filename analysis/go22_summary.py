"""Recompute matched Go22 evidence from transactions, models and replayed games."""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.go22_functions import ARMS, CACHE, DELAYS, OUT, SEEDS, passed, report, restore, save
from mqr.studies.go22_ring import DT, LINKED, UNPROTECTED, View, basis


def load(name: str, seed: int) -> dict:
    d = json.loads((OUT / f"{name}-{seed}.json").read_text())
    assert d["seed"] == seed
    return d


def diff_pp(values: list[float]) -> list[float]:
    assert len(values) == 16
    mean = 100 * st.mean(values)
    delta = 100 * 2.13144954556 * st.stdev(values) / 4
    return [mean, mean - delta, mean + delta]


def full_support(model, ref_view: View) -> dict:
    """Exhaustive sign audit on one unseen timing pattern in canonical coordinates."""
    code = torch.arange(4096)[:, None]
    bits = (2 * ((code >> torch.arange(12)) & 1) - 1).to(DT).reshape(-1, 2, 6)
    times = ref_view.ages[:1].expand(len(bits), -1, -1)
    answers = [bits[:, 0, 1], bits[:, 0, 1], bits[:, 0, 4] * bits[:, 1, 2],
               bits[:, 0, 5] * bits[:, 1, 0]]
    hits = []
    frozen = model.copy()
    frozen.theta.zero_()
    changed = 0
    for key, target in enumerate(answers):
        x = View(bits, times, torch.full((len(bits),), key))
        pre = model.evaluate(x)[0] > 0
        hits.append(pre == (target > 0))
        changed += int((pre != (frozen.evaluate(x)[0] > 0)).sum())
    good = torch.stack(hits, 1)
    out = dict(marginal=float(good.double().mean()), all_four_keys=float(good.all(1).double().mean()),
               reset_angle_changes=changed)
    if model.issued == 1:
        assert out["marginal"] <= .875 and out["all_four_keys"] <= .5
    return out


def individual(arm: str, seed: int, data: dict) -> dict:
    stats = load("train-" + arm, seed)
    model, bank, replay = restore(CACHE / f"{arm}-{seed}.pt")
    stages, windows = stats["stages"], stats["receipts"]
    assert len(stages) == 33 and len(windows) == 32
    assert stats["order"] == data["order"] and stats["arm"] == model.arm == arm
    assert stats["routes"] == model.routes and report(model, data["sealed"]) == stages[-1]
    assert stats["delays"]["0"] == stages[-1]
    steps = [r["steps"][r["operation"]]["step"] for r in windows]
    all_steps = [b["step"] for r in windows for b in r["steps"].values() if "step" in b]
    if arm not in UNPROTECTED:
        assert all(t["violations"] == 0 for t in steps)
    for i, r in enumerate(windows):
        y = data["stream"][i // 4]["windows"][i % 4].labels
        assert r["labels"] == (y > 0).int().tolist()
        assert len(r["labels"]) == 16 and steps[i]["replay"] == 4
        assert r["key"] == "ABCD".index(data["order"][i // 4])
        for name, pre in r["pre"].items():
            assert sum(a == b for a, b in zip(r["labels"], pre)) == r["steps"][name]["step"]["correct"]
        if r["operation"] != "reuse":
            assert all(r["steps"][r["operation"]]["checks"].values())
    qualified = len(bank.view) == 16 and all(passed(stages[0][k]) for k in "AB")
    retained = all(x[k]["accuracy"] >= max(.8, stages[0][k]["accuracy"] - .05)
                   for x in stages for k in "AB")
    new = {}
    for k in "CD":
        pos = 4 * stats["order"].index(k)
        back = 4 * stats["order"].rindex(k)
        first = next((j for j in range(5) if passed(stages[pos + j][k])), None)
        new[k] = dict(first=None if first is None else 16 * first, returned=passed(stages[back][k]),
                      after16=stages[pos + 1][k]["quartet"], first_end=stages[pos + 4][k]["quartet"],
                      before_return=stages[back][k]["quartet"], final=stages[-1][k]["quartet"])
    joint = qualified and retained and all(
        new[k]["first"] is not None and new[k]["returned"] and passed(stages[-1][k]) for k in "CD")
    mean_new = lambda x: st.mean(x[k]["quartet"] for k in "CD")
    games = load("games-" + arm, seed)
    matches = {m: games[m]["summary"] for m in ("live", "frozen")}
    changed = eligible = net = 0
    for mode in matches:
        assert len(games[mode]["record"]["games"]) == 16
        assert matches[mode]["feedback"] == 16 * matches[mode]["attempts"] + matches[mode]["pending"]
    for live, fixed in zip(games["live"]["record"]["games"], games["frozen"]["record"]["games"]):
        assert (live["opening"], live["color"]) == (fixed["opening"], fixed["color"])
        # Only matched public queries count. Later board positions may differ.
        f = {d["key"]: d["pick"] for d in fixed["decisions"]}
        for d in live["decisions"]:
            if d["version"] and d["key"] in f:
                eligible += 1
                changed += int(d["pick"] != f[d["key"]])
                net += int(d["pick"] == d["label"]) - int(f[d["key"]] == d["label"])
    # Logical payloads, not allocator RSS. Guard/replay are shared among branches.
    def memory(lesson):
        v = lesson.view
        return sum(t.numel() * t.element_size() for t in (v.keys, v.signs, v.ages))
    old_bytes = memory(bank) + 16 * len(bank.view) + memory(replay) + 8 * len(replay.view)
    archived = set()
    peaks = []
    for i, r in enumerate(windows):
        peaks.append(r["peak"] + old_bytes + len(archived) * 8 * 208)
        if i % 4 == 3 and r["key"] > 1 and arm in ("pool", "linked", "dynamic"):
            archived.add(r["key"])
    support = full_support(model, data["sealed"][0].view)
    singular = torch.cat([torch.linalg.svdvals(basis(t)[0]).flatten() for t in model.theta])
    return dict(
        seed=seed, qualified=qualified, retained=retained, joint=joint, new=new,
        old_initial=st.mean(stages[0][k]["accuracy"] for k in "AB"),
        old_worst=min(x[k]["accuracy"] for x in stages for k in "AB"),
        old_final=st.mean(stages[-1][k]["accuracy"] for k in "AB"),
        end_new=mean_new(stages[-1]), after16=st.mean(n["after16"] for n in new.values()),
        first_end=st.mean(n["first_end"] for n in new.values()),
        before_return=st.mean(n["before_return"] for n in new.values()),
        prequential=sum(r["steps"]["reuse"]["step"]["correct"] for r in windows) / 512,
        cut=mean_new(stats["cut"]), disabled=mean_new(stats["disabled"]),
        delays={str(d): mean_new(stats["delays"][str(d)]) for d in DELAYS},
        attempts=len(steps), accepted=sum(t["accepted"] for t in steps),
        step_sum=sum(t["step"] for t in steps), raw_sum=sum(t["raw"] for t in steps),
        backtracked=sum(t["backtracks"] > 0 for t in steps),
        projected=sum(t["projected"] for t in steps),
        projected_accepted=sum(t["projected"] and t["accepted"] for t in steps),
        failed_kkt=sum(not t["converged"] for t in steps),
        violation_windows=sum(bool(t["violations"]) for t in steps),
        min_slack=min(t["slack"] for t in steps), normals=max(t["normal_bytes"] for t in steps),
        shadow_attempts=len(all_steps)-len(steps), shadow_replay=4 * (len(all_steps)-len(steps)),
        rejected_recall=sum(b.get("recall") is False for r in windows for b in r["steps"].values()),
        actions=Counter(r["operation"].split("-")[0] for r in windows[::4]),
        trials=Counter(n.split("-")[0] for r in windows[::4] for n in r["steps"]),
        sleep=sum(r["sleep"] for r in windows), wake=sum(r["wake"] for r in windows),
        slots=model.issued, allocated=len(model.weights), params=stats["parameters"],
        current_bytes=stats["resident"][-1], peak_accounted=max(peaks),
        bank_replay_bytes=old_bytes, archived_bytes=len(archived) * 8 * 208,
        max_inference_state=96 * (2 if arm in LINKED and model.issued > 1 else 1),
        terms=sum(r["terms"] for r in windows), seconds=stats["seconds"],
        min_singular=float(singular.min()), max_singular=float(singular.max()), **support,
        **matches, eligible=eligible, changed=changed, net=net,
        win_difference=(matches["live"]["wins"] - matches["frozen"]["wins"]) / 16,
    )


def aggregate(rows: list[dict]) -> dict:
    totals = ("qualified", "retained", "joint", "attempts", "accepted", "projected",
              "projected_accepted", "failed_kkt", "backtracked", "violation_windows",
              "shadow_attempts", "shadow_replay", "rejected_recall", "sleep", "wake", "eligible",
              "changed", "net", "reset_angle_changes")
    result = {k: (sum if k in totals else st.mean)(s[k] for s in rows)
              for k, value in rows[0].items() if k != "seed" and isinstance(value, (int, float))}
    for mode in ("live", "frozen"):
        result[mode] = {k: sum(x[mode][k] for x in rows) for k in rows[0][mode]}
    for key in ("actions", "trials"):
        result[key] = sum((s[key] for s in rows), Counter())
    result["delays"] = {str(d): st.mean(x["delays"][str(d)] for x in rows) for d in DELAYS}
    for k in "CD":
        series = [s["new"][k] for s in rows]
        result[k] = dict(hist=Counter(str(x["first"]) for x in series),
                         returned=sum(x["returned"] for x in series),
                         final=st.mean(x["final"] for x in series))
    result["win_pp"] = diff_pp([s["win_difference"] for s in rows])
    return result


def summarize() -> dict:
    by_seed = {arm: [] for arm in ARMS}
    layouts = []
    for seed in SEEDS:
        data = restore(CACHE / f"data-{seed}.pt")
        raw = load("inputs", seed)
        assert raw["layouts"] == data["layouts"]
        layouts.extend(data["layouts"])
        for arm in ARMS:
            by_seed[arm].append(individual(arm, seed, data))
    assert len(layouts) == len(set(layouts)) == 424 * len(SEEDS)
    results = {arm: aggregate(rows) for arm, rows in by_seed.items()}
    contrasts = {}
    for u, v in (("guard","free"),("guard","veto"),("mixed","mixed_free"),("mixed","mixed_veto"),
                 ("fixed","decay"),("fixed","register"),("fixed","compensated"),("dynamic","guard"),
                 ("dynamic","pool"),("dynamic","naive"),("dynamic","wide"),("dynamic","fixed"),
                 ("linked","dynamic")):
        pairs = list(zip(by_seed[u], by_seed[v]))
        metrics = {k: diff_pp([a[k] - b[k] for a,b in pairs]) for k in (
            "old_worst", "joint", "retained", "end_new", "after16", "prequential", "before_return")}
        for d in DELAYS:
            metrics[f"delay_{d}"] = diff_pp([a["delays"][str(d)] - b["delays"][str(d)] for a,b in pairs])
        contrasts[f"{u}_minus_{v}"] = metrics
    return dict(seeds=SEEDS, layouts=len(layouts), games=32*len(ARMS)*len(SEEDS),
                plies=sum(r[m]["plies"] for r in results.values() for m in ("live","frozen")),
                by_arm=results, paired_pp=contrasts, per_seed=by_seed)


if __name__ == "__main__":
    torch.set_num_threads(1)
    save(OUT.parent / "go22_summary.json", summarize())
