"""E19 follow-up. Compare 6/12 confirmations, release rules, and causal pre-waking."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np

from experiments.shore_go import Expanding, PHASES, ROOT, measures, run_student
from experiments.shore_go_noise import PLAN
from mqr.studies.shore_go import tier


OUT = ROOT / "analysis/results/shore_go_wake.json"


class GapWake(Expanding):
    """One-game speculative lease when the previous short-run duration recurs."""

    def __init__(self, anticipate: bool):
        super().__init__("grow")
        self.anticipate = anticipate
        self.recent = deque(maxlen=4)
        self.last_gap = None
        self.streak = 0
        self.lease = None

    def start(self) -> None:
        if self.started:
            raise ValueError("unfinished episode")
        if self.anticipate and self.streak == self.last_gap and self.state.width < self.owned:
            self.lease = self.deployed
            self.deployed = self.owned
            self.state.resize(self.owned)
            self.recent.clear()
            self.cost["predict"] += 1
        super().start()

    def settle(self, correct: bool | None) -> None:
        if self.pending is None:
            raise ValueError("no commitment")
        saved = self.ledger[self.pending[0]].saved
        need = 0 if saved is None else tier(saved)
        super().settle(correct)
        if self.lease is not None:
            if need > self.lease:
                self.cost["useful"] += 1
            elif self.state.width == self.deployed:
                self.deployed = self.lease
                self.state.resize(self.lease)
                self.recent.clear()
            self.lease = None
        if need > 8 and self.streak:
            self.last_gap = self.streak
        self.streak = self.streak + 1 if need == 8 else 0


def experiment(job: tuple[int, bool]) -> tuple:
    seed, variable = job
    learners = {"grow": Expanding("grow"), "fast": GapWake(False),
                "forecast": GapWake(True), "keep": Expanding("keep")}
    phases = list(PHASES)
    if variable:
        rng = random.Random(seed + 29901)
        for i in (4, 7):
            phases[i] = "A", rng.randint(4, 12)
    else:
        learners.update({"grow12": Expanding("grow", verification=12),
                         "large": Expanding("large"), "large12": Expanding("large", verification=12)})
    rows = run_student(seed, learners=learners, phases=tuple(phases))
    results = {}
    for name, run in rows.items():
        stats = measures(run)
        stats.update({
            "predictions": run["cost"].get("predict", 0), "useful": run["cost"].get("useful", 0),
            "return_hit": sum(s["hits"] for s in [run["stages"][5], run["stages"][8]]) / 64,
            "games": run["games"],
        })
        results[name] = {"stats": stats, "trace": run["trace"], "events": run["events"]}
    return variable, {"seed": seed, "phases": phases, "trials": results}


def summarize(rows: list) -> dict:
    idx = np.random.default_rng(23533).integers(len(rows), size=(10_000, len(rows)))
    series, stats, effects = {}, {}, {}
    for key in rows[0]["trials"]:
        values = [r["trials"][key]["stats"] for r in rows]
        series[key] = {name: np.array([v[name] for v in values]) for name in values[0]}
        stats[key] = {name: float(x.mean()) for name, x in series[key].items()}
    for left, right in (("forecast", "fast"), ("forecast", "grow"), ("fast", "grow"),
                        ("grow12", "grow"), ("grow12", "large12")):
        if left not in series:
            continue
        group = {}
        for name in ("resident", "online", "paid", "primary", "cold", "return_hit",
                     "recall_drop", "bc_online", "n80_capped", "n80_reached"):
            delta = series[left][name] - series[right][name]
            group[name] = [float(delta.mean()), *np.quantile(delta[idx].mean(1), [.025, .975]).tolist()]
        effects[f"{left}_minus_{right}"] = group
    return {"means": stats, "effects": effects,
            "games": sum(r["stats"]["games"] for row in rows for r in row["trials"].values())}


def main() -> None:
    groups = {"fixed": [], "variable": []}
    jobs = [(seed, variable) for variable in (False, True) for seed in range(23501, 23533)]
    with ProcessPoolExecutor(max_workers=3) as workers:
        for variable, row in workers.map(experiment, jobs):
            groups["variable" if variable else "fixed"].append(row)
    out = {"plan": sha256(PLAN.read_bytes()).hexdigest(), "streams": groups,
           "summary": {name: summarize(rows) for name, rows in groups.items()}}
    OUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

