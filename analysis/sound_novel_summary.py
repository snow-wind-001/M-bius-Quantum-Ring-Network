"""Paired, per-student E18 quantitative modifier contrasts."""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np

from experiments.sound_novel import DATA, DOMAINS, MODES, OUTPUT, PLAN, SEEDS


DEST = DATA / "sound_novel_summary.json"


def measures(row: dict) -> dict:
    stages = row["stages"]
    held = stages[6:10]
    n80 = [value for s in held for value in s["n80"]]
    if len(row["games"]) != 48 or len(stages) != 12 or row["paid"] != sum(s["cost"] for s in stages):
        raise AssertionError("incomplete stream")
    for s in stages:
        if len(s["buys"]) != 128 or s["cost"] != s["buys"].count("1"):
            raise AssertionError("purchase mismatch")
        if len(s["correct"]) != 128 or s["hits"] != s["correct"].count("1"):
            raise AssertionError("hit mismatch")
    return {
        "total_paid": row["paid"], "before": sum(s["cost"] for s in stages[:6]),
        "paid": sum(s["cost"] for s in held), "joint_entry": float(np.mean(row["joint_entry"])),
        "stage_entry": float(np.mean([s["entry"] for s in held])),
        "online": sum(s["hits"] for s in held) / 512,
        "first": sum(s["first_hits"] for s in held) / 32,
        "end": float(np.mean([s["exit"] for s in held])),
        "n80_reached": sum(v is not None for v in n80) / len(n80),
        "n80_capped": float(np.mean([17 if v is None else v for v in n80])),
        "locally_sealed": sum(s["sealed"] for s in held) / 32,
        "old0": row["old"][5], "old_final": row["old"][-1],
        "old_drop": max(0., row["old"][5] - min(row["old"][6:])),
        "return": stages[10]["hits"] / 128, "return_paid": stages[10]["cost"],
        "recombine": stages[11]["hits"] / 128, "law_present": int(row["formula_at_entry"] is not None),
        "law_match": None if row["law_match"] is None else int(row["law_match"]),
    }


def summarize(rows: dict) -> dict:
    if set(rows) != set(map(str, SEEDS)):
        raise AssertionError("wrong students")
    metrics, summary = {}, {}
    for mode in MODES:
        stream = [rows[str(s)][mode] for s in SEEDS]
        per_person = [measures(row) for row in stream]
        signals = {key: np.array([p[key] for p in per_person]) for key in per_person[0]
                   if per_person[0][key] is not None}
        metrics[mode] = signals
        summary[mode] = {key: float(v.mean()) for key, v in signals.items()}
        summary[mode]["by_word"] = {
            key: np.mean([[s[key] for s in row["stages"][6:10]] for row in stream], axis=0).tolist()
            for key in ("entry", "hits", "cost", "exit")}
    idx = np.random.default_rng(18499).integers(0, len(SEEDS), (10_000, len(SEEDS)))
    effects = {}
    for mode in MODES:
        if mode == "oracle":
            continue
        pair = {}
        for key, x in metrics["oracle"].items():
            delta = x - metrics[mode][key]
            pair[key] = [float(delta.mean()), *np.quantile(delta[idx].mean(1), [.025, .975]).tolist()]
        effects[mode] = pair
    primary = effects["table_stop"]
    return {"mean": summary, "oracle_minus": effects,
            "joint": primary["paid"][2] < 0 and primary["online"][1] > -.02}


def main() -> None:
    rows = json.loads(OUTPUT.read_text())
    if rows["plan"] != sha256(PLAN.read_bytes()).hexdigest():
        raise ValueError("changed plan")
    for path, digest in rows["inputs"].items():
        if sha256((DATA / path).read_bytes()).hexdigest() != digest:
            raise ValueError("changed language inputs")
    result = {domain: summarize(rows["streams"][domain]) for domain in DOMAINS}
    result["digest"] = sha256(OUTPUT.read_bytes()).hexdigest()
    DEST.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

