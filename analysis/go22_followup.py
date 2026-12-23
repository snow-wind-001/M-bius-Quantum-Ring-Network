"""Summarize fresh-seed Go22 interference tests without pooling the two tasks."""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.go22_summary import diff_pp
from experiments.go22_functions import OUT, passed, save
from experiments.go22_interference import DEST, FOLLOW, STUDIES


def score(study: str, name: str, seed: int, dest: Path = DEST) -> dict:
    raw = json.loads((dest / f"{study}-{name}-{seed}.json").read_text())
    data = raw["train"]
    assert (data["seed"], data["study"], data["variant"]) == (seed, study, name)
    x, records = data["stages"], data["receipts"]
    assert len(x) == 33 and len(records) == 32
    steps = [r["steps"][r["operation"]]["step"] for r in records]
    assert all(t["replay"] == 4 for t in steps)
    if name != "free":
        assert not any(t["violations"] for t in steps)
    for r in records:
        assert len(r["labels"]) == 16
        if r["operation"] != "reuse":
            assert all(r["steps"][r["operation"]]["checks"].values())
    qualified = len(data["floors"]) == 16 and all(passed(x[0][k]) for k in "AB")
    held = all(t[k]["accuracy"] >= max(.8, x[0][k]["accuracy"]-.05) for t in x for k in "AB")
    first, returned, final = [], [], []
    for k in "CD":
        i = data["order"].index(k) * 4
        j = data["order"].rindex(k) * 4
        first.append(next((16*n for n in range(5) if passed(x[i+n][k])), None))
        returned.append(passed(x[j][k]))
        final.append(passed(x[-1][k]))
    results = {m: raw[m]["summary"] for m in ("live", "frozen")}
    for m in results:
        assert len(raw[m]["record"]["games"]) == 16
    return dict(
        qualified=qualified, retained=held, joint=qualified and held and None not in first and
        all(returned) and all(final), old_worst=min(t[k]["accuracy"] for k in "AB" for t in x),
        old_final=st.mean(x[-1][k]["accuracy"] for k in "AB"),
        prequential=sum(r["steps"]["reuse"]["step"]["correct"] for r in records) / 512, first=first,
        returned=sum(returned), final=sum(final), after16=first.count(16),
        final_new=st.mean(x[-1][k]["quartet"] for k in "CD"),
        paired=data.get("paired_opposites"), active=sum(t["projected"] for t in steps),
        accepted=sum(t["accepted"] for t in steps), step_sum=sum(t["step"] for t in steps),
        failed_kkt=sum(not t["converged"] for t in steps),
        violation_windows=sum(bool(t["violations"]) for t in steps),
        shadow_attempts=sum(sum("step" in b for b in r["steps"].values())-1 for r in records),
        slots=data["issued"], terms=sum(r["terms"] for r in records),
        actions=Counter(r["operation"].split("-")[0] for r in records[::4]),
        **results, seed=seed,
    )


def aggregate(rows: list[dict]) -> dict:
    totals = ("qualified","retained","joint","returned","final","after16","active",
              "accepted","failed_kkt","violation_windows","shadow_attempts")
    stats = {k: (sum if k in totals else st.mean)(s[k] for s in rows)
             for k,v in rows[0].items() if isinstance(v, (int,float)) and k != "seed"}
    stats["actions"] = sum((s["actions"] for s in rows), Counter())
    for m in ("live","frozen"):
        stats[m] = {k: sum(s[m][k] for s in rows) for k in rows[0][m]}
    stats["win_pp"] = diff_pp([(s["live"]["wins"] - s["frozen"]["wins"])/16 for s in rows])
    return stats


def analyze() -> dict:
    result = {}
    for study, arms in STUDIES.items():
        ids = []
        for seed in FOLLOW:
            info = json.loads((DEST / f"{study}-input-{seed}.json").read_text())
            ids.extend(info["layouts"])
        assert len(ids) == len(set(ids)) == 424 * len(FOLLOW)
        rows = {name: [score(study, name, s) for s in FOLLOW] for name in arms}
        stats = {name: aggregate(r) for name,r in rows.items()}
        contrasts = {name: {k: diff_pp([a[k] - b[k] for a,b in zip(rows["current"], rows[name])])
                            for k in ("old_worst", "retained", "joint", "prequential", "final_new")}
                     for name in arms if name != "current"}
        result[study] = dict(by_arm=stats, current_minus_control_pp=contrasts, per_seed=rows,
                             games=len(arms)*32*len(FOLLOW),
                             plies=sum(r[m]["plies"] for r in stats.values() for m in ("live","frozen")))
    return result


if __name__ == "__main__":
    save(OUT.parent / "go22_followup.json", analyze())
