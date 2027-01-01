"""Read archived cohort IV decisions and classify every D growth rejection."""
from __future__ import annotations

import json
from collections import Counter

from experiments import go23_expansion as study
from experiments import go24_review as review


def classify(run: dict, order: str) -> dict:
    """Recompute current-panel gates and distinguish numerical acceptance from publication."""
    idx = 4 * order.index("D")
    decision = run["decisions"][idx]
    steps = decision["steps"]
    name, = [k for k in steps if k.startswith("grow")]
    candidate = steps[name]
    actual = steps[decision["operation"]]
    reference = steps["reuse"]["scores"]
    proposed = candidate["scores"]
    failures = []
    for k in range(2):
        a, b = proposed[k], reference[k]
        failures.append(dict(hits=a["hits"] < b["hits"] + 1,
                             loss=a["loss"] > b["loss"] - .01,
                             pair=min(a["both_0"], a["both_1"]) < .8))
    issues = [key for key in failures[0] if any(f[key] for f in failures)]
    old = all(proposed[i]["accuracy"] >= max(.8, reference[i]["accuracy"] - .05)
              for i in (2, 3))
    assert candidate["checks"] == dict(old=old, recall=candidate.get("recall", True),
                                       new=not issues)
    assert decision["operation"] in ("reuse", name)
    step = candidate["step"]
    return dict(grew=bool(decision["new"]), operation=decision["operation"], failures=failures,
                issues=issues, numerical=step["accepted"] and step["step"] > 1e-9,
                floor=candidate["feasible"] and step["slack"] >= -1e-8,
                old=old, archive=candidate.get("recall", True), joint=run["result"]["joint"],
                fallback_step=actual["step"]["step"], breach=run["result"]["breach"],
                first_D=idx+1, accepted_current=candidate["checks"]["new"])


def audit() -> dict:
    """Check prefix equality, paid comparisons and retrospective rescue on 32 paired streams."""
    rows = []
    for seed in review.SEEDS:
        first = review.load_run(study.OUT, seed)
        second = review.load_run(review.OUT, seed)
        assert all(first[k] == second[k] for k in ("seed", "order", "rule"))
        order = first["order"]
        intact = first["runs"]["combined"]
        altered = second["runs"]["balanced"]["combined"]
        complete = classify(intact, order)
        split = classify(altered, order)
        assert complete["grew"] and complete["joint"]
        assert split["grew"] == split["joint"]
        assert all(split[k] for k in ("numerical", "floor", "old", "archive"))
        assert split["accepted_current"] == split["grew"]
        replay = second["runs"]["balanced"].get("forced")
        assert (replay is None) == split["grew"]
        if replay:
            idx = 4 * order.index("D")
            assert replay["vectors"][:idx+1] == altered["vectors"][:idx+1]
            assert replay["decisions"][:idx] == altered["decisions"][:idx]
            for key in ("steps", "pre", "terms", "labels"):
                assert replay["decisions"][idx][key] == altered["decisions"][idx][key]
            assert replay["decisions"][idx]["new"] and replay["result"]["joint"]
        rows.append(dict(seed=seed, order=order, complete=complete, balanced=split,
                         replayed=replay is not None,
                         D16_replay=(replay or altered)["result"]["skill"]["D"]["first_window"]))
    rejected = [r["balanced"] for r in rows if r["replayed"]]
    return dict(n=len(rows), rejected=len(rejected), intact_joint=sum(r["complete"]["joint"] for r in rows),
                failed=dict(Counter(k for r in rejected for k in r["issues"])),
                disjoint=dict(Counter("+".join(r["issues"]) for r in rejected)),
                updated_reuse=sum(r["operation"] == "reuse" and r["fallback_step"] > 0 for r in rejected),
                old_breaches_in_D=sum(r["breach"] in range(r["first_D"], r["first_D"]+4) for r in rejected),
                D16_replay=sum(r["D16_replay"] for r in rows), rows=rows)


if __name__ == "__main__":
    results = audit()
    (study.ROOT / "bridge_shadow_audit.json").write_text(json.dumps(results, indent=2) + "\n")
    print({k: v for k, v in results.items() if k != "rows"})
