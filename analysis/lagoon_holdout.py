"""Post-hoc retention on repeated sealed items, independent of the training code."""
import json
from pathlib import Path

import numpy as np

from analysis.sail_summary import paired

OUT = Path(__file__).resolve().parent / "results"


def audit(history: list[dict]) -> dict:
    """Score six waves of 16 fixed, never taught triples without counting new hits as retention."""
    assert [h["after"] for h in history] == [8, 16, 24, 32, 40, 48]
    hit = np.asarray([h["trial_hits"] for h in history])
    assert hit.shape == (6, 16, 3) and np.isin(hit, [0, 1]).all()
    assert hit.sum(axis=(1, 2)).tolist() == [h["parts"] for h in history]
    ok = hit.astype(bool).all(axis=2)
    assert ok.sum(axis=1).tolist() == [h["correct"] for h in history]
    initial = ok[0]
    seen = ok.any(axis=0)
    lost = (ok[:-1] & ~ok[1:]).any(axis=0)
    rates = ok.mean(axis=1)
    return dict(first=int(initial.sum()), ever=int(seen.sum()), last=int(ok[-1].sum()),
                first_lost=int((initial & lost).sum()), first_missing=int((initial & ~ok[-1]).sum()),
                lost=int(lost.sum()), missing=int((seen & ~ok[-1]).sum()),
                from_first=float(rates[0]-rates.min()),
                drawdown=float((np.maximum.accumulate(rates)-rates).max()),
                waves=rates.tolist())


def group(data: dict) -> dict:
    """Return counts and seed-paired intervals. No pooling across students for the intervals."""
    results = {}
    for name in data["means"]:
        if name == "late":
            continue
        students = [audit(row[name]["blind"]) for row in data["rows"].values()]
        assert len(students) == 32
        results[name] = dict(
            counts={k:sum(s[k] for s in students) for k in (
                "first", "ever", "last", "first_lost", "first_missing", "lost", "missing")},
            from_first=paired([s["from_first"] for s in students]),
            drawdown=paired([s["drawdown"] for s in students]),
            waves=np.mean([s["waves"] for s in students], axis=0).tolist(),
            students=students)
    for item in results.values():
        item["excess_drawdown"] = paired([s["drawdown"] - b["drawdown"] for s,b in
                                        zip(item["students"], results["semantic"]["students"], strict=True)])
    return results


def main() -> None:
    study = json.loads((OUT / "lagoon_study.json").read_text())
    guard = json.loads((OUT / "lagoon_guard.json").read_text())
    result = {name:group(data) for name,data in {"primary":study, **guard}.items()}
    (OUT / "lagoon_holdout.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
