"""E6 finite delayed signs. External task metadata is never an argument to Relay."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from mqr.studies.relay_lifecycle import POLICIES, WORDS, Relay, encode, sign

SEEDS = tuple(range(46101, 46133))
OUT = Path("analysis/results/relay_lifecycle.json")


def stream(seed: int) -> list[dict]:
    """Draw task-blind three-symbol observations, delayed labels and a fresh monitor."""
    rng = np.random.default_rng(seed)
    a, b, c, d, e = rng.choice([-1., 1.], size=5)
    x, y, z = WORDS.T
    targets = {"A": a*y, "B": sign(b*(x+z)), "C": sign(c*(x+z)+e*y), "D": d*x}
    stages = [("A", "first"), ("B", "tune"), ("C", "readout")]
    i = int(rng.integers(3))
    stages.insert(i+1, (stages[i][0], "repeat"))
    stages += [("D", "capacity"), (str(rng.choice(list("ABC"))), "reuse"), ("D", "return")]
    stages.insert(int(rng.integers(1, 8)), ("noise", "noise"))
    rows = []
    for task, case in stages:
        train = rng.integers(8, size=64)
        panel = rng.permutation(np.tile(np.arange(8), 8))
        truth = targets.get(task)
        y_train = rng.choice([-1., 1.], size=64) if truth is None else truth[train]
        y_panel = rng.choice([-1., 1.], size=64) if truth is None else truth[panel]
        rows.append(dict(task=task, case=case, truth=truth, x=WORDS[train], y=y_train,
                         panel=WORDS[panel], labels=y_panel))
    return rows


def evidence(model: Relay, slot: int, *, commit: bool) -> dict:
    """Separately sign off only positive, exhaustive no-ring interventions."""
    before = model.model.bytes()
    start = perf_counter()
    meter = model.meter.copy()
    report = model.propose_close(slot)
    denied = False
    try:
        model.release(report)
    except ValueError:
        denied = True
    assert denied and model.model.bytes() == before
    if report.passed and commit:
        signed = model.approve(report, "enumeration-check")
        model.release(signed)
        assert model.model.bytes() < before and model.model.slack() >= -1e-10
    elif not report.passed:
        try:
            model.approve(report, "enumeration-check")
        except ValueError:
            pass
        else:
            raise AssertionError("Cannot approve a failed intervention")
        assert model.model.bytes() == before
    return dict(slot=slot, checked=report.checked, slack=report.slack, passed=report.passed,
                released=report.passed and commit, unsigned_denied=denied,
                rotations=model.meter["rotations"] - meter["rotations"],
                readout_macs=model.meter["readout_macs"] - meter["readout_macs"],
                ms=(perf_counter()-start)*1000,
                bytes_saved=before-model.model.bytes())


def episode(rows: list[dict], policy: str) -> dict:
    """One student across all eight phases; only the external auditor sees task identities."""
    learner = Relay(policy)
    log, refs = [], {}
    checkpoint_bytes = 0
    saved_reclaim = None
    for index, row in enumerate(rows):
        truth = row["truth"]
        before = sign(learner.model.score(WORDS))
        pre = .5 if truth is None else float((before == truth).mean())
        # One read-only latency probe outside the metered transaction, including signs.
        probe_x = row["x"].reshape(4, 16, 3)
        start = perf_counter()
        for batch in probe_x:
            sign(learner.model.score(batch))
        probe_ms = (perf_counter()-start)*1000
        t0 = perf_counter()
        learner.begin()
        train_hits, live_ms, resume_ms = 0, 0., 0.
        for t in range(0, 64, 16):
            start = perf_counter()
            pred = learner.predict(row["x"][t:t+16])
            live_ms += (perf_counter() - start)*1000
            if index == 4 and t == 32:
                start = perf_counter()
                snapshot = learner.checkpoint()
                checkpoint_bytes = len(snapshot)
                learner = Relay.restore(snapshot)
                assert learner.checkpoint() == snapshot and np.array_equal(pred, learner.pending)
                resume_ms += (perf_counter() - start)*1000
            target = row["y"][t:t+16]
            train_hits += int((pred == target).sum())
            learner.feedback(target)
        learner.inspect(row["panel"])
        report = learner.decide(row["labels"])
        elapsed = (perf_counter() - t0)*1000 - resume_ms
        # No exam feedback or external route is returned to the learner.
        post = sign(learner.model.score(WORDS))
        score = .5 if truth is None else float((post == truth).mean())
        old = {name: float((sign(learner.model.score(WORDS, route)) == expected).mean())
               for name, (route, expected, _) in refs.items()}
        loss = max([0.] + [refs[k][2]-v for k, v in old.items()])
        if truth is not None and score >= .8 and row["task"] not in refs:
            refs[row["task"]] = learner.model.active, truth, score
        check = []
        if policy == "elastic":
            for slot in report["sleep"]:
                result = evidence(learner, slot, commit=False)
                check.append(result)
        if policy == "pool" and index == 0:
            # A separate fork proves release is possible without changing the comparison.
            fork = Relay.restore(learner.checkpoint())
            unused = sorted(set(fork.model.slots()) - fork.model.awake())
            if unused:
                saved_reclaim = evidence(fork, unused[0], commit=True)
        log.append(dict(task=row["task"], case=row["case"], score=score, before=pre,
                        hits=train_hits, old=old, forgetting=loss, closure=check,
                        total_ms=elapsed, live_and_design_ms=live_ms, probe_ms=probe_ms, **report))
    deterministic = [r for r in log if r["case"] != "noise"]
    noise, = [r for r in log if r["case"] == "noise"]
    worst = max(t["forgetting"] for t in log)
    useful = sum(r["score"] >= .8 for r in deterministic)
    all_candidates = [c for r in log for c in r["candidates"]]
    return dict(log=log, successful=useful, joint=useful == 7 and worst == 0 and noise["op"] == "frozen",
                old_drop=worst, online=sum(r["hits"] for r in log)/512,
                charged=sum(r["meter"]["teach"] + r["meter"]["monitor"] for r in log),
                teaching=sum(r["meter"]["teach"] for r in log),
                rotations=sum(r["meter"]["rotations"] for r in log),
                live_rotations=sum(r["meter"]["live_rotations"] for r in log),
                closure_rotations=sum(e["rotations"] for r in log for e in r["closure"]),
                closure_macs=sum(e["readout_macs"] for r in log for e in r["closure"]),
                closure_ms=sum(e["ms"] for r in log for e in r["closure"]),
                readout_macs=sum(r["meter"]["readout_macs"] for r in log),
                gram_macs=sum(r["meter"]["gram_macs"] for r in log),
                solves=sum(r["meter"]["solves"] for r in log),
                pinv=sum(r["meter"]["pinv"] for r in log),
                attempts=sum(c["attempts"] for c in all_candidates),
                accepted=sum(c["accepted"] for c in all_candidates),
                projected=sum(c["projected"] for c in all_candidates),
                selected_length=sum(r["candidates"][r["winner"]]["length"]
                                    for r in log if r["winner"] is not None),
                peak=max(r["meter"]["peak"] for r in log),
                shadow_peak=max(r["meter"]["shadow_peak"] for r in log),
                optimizer_peak=max(r["meter"]["optimizer_bytes"] for r in log),
                protection_bytes=log[-1]["protection_bytes"],
                readout_params=log[-1]["readout_params"], active_params=log[-1]["active_params"],
                final_bytes=learner.model.bytes(), final_slots=len(learner.model.slots()),
                active_ring_phases=sum(r["active"] for r in log),
                active_state_bytes=16*len(learner.model.awake()),
                checkpoint_bytes=checkpoint_bytes, retire_control=saved_reclaim,
                ms=sum(r["total_ms"] for r in log), probe_ms=sum(r["probe_ms"] for r in log))


def summarize(records: list[dict]) -> dict:
    """Count proposed, feasible, published and successful events separately."""
    outputs = {}
    for p in POLICIES:
        runs = [r["runs"][p] for r in records]
        table = {}
        for case in ("first", "repeat", "tune", "readout", "capacity", "reuse", "noise", "return"):
            rows = [row for r in runs for row in r["log"] if row["case"] == case]
            assert len(rows) == len(runs)
            branches = [c for row in rows for c in row["candidates"]]
            table[case] = dict(published=dict(Counter(r["op"] for r in rows)),
                               successful=sum(r["score"] >= .8 for r in rows),
                               pre_success=sum(r["before"] >= .8 for r in rows),
                               mean_score=mean(r["score"] for r in rows),
                               proposed=dict(Counter(c["op"] for c in branches)),
                               feasible=dict(Counter(c["op"] for c in branches if c["safe"])),
                               growth_success=sum(r["score"] >= .8 and r["op"] == "grow" for r in rows))
        closed = [e for r in runs for t in r["log"] for e in t["closure"]]
        positive = [r["retire_control"] for r in runs if r["retire_control"] is not None]
        outputs[p] = dict(joint=sum(r["joint"] for r in runs), cases=table,
                          sleep=sum(len(t["sleep"]) for r in runs for t in r["log"]),
                          closure_failed=sum(not e["passed"] for e in closed),
                          closure_released=sum(e["released"] for e in closed),
                          positive_released=sum(e["released"] for e in positive),
                          mean={key: mean(r[key] for r in runs) for key, v in runs[0].items()
                                if type(v) in (float, int)})
    rng = np.random.default_rng(46181)
    idx = rng.integers(len(records), size=(10000, len(records)))
    contrasts = {}
    for p in POLICIES:
        if p == "elastic":
            continue
        contrasts[p] = {}
        for k in ("joint", "online", "successful", "rotations", "live_rotations", "final_bytes"):
            v = np.array([float(r["runs"]["elastic"][k])-float(r["runs"][p][k]) for r in records])
            contrasts[p][k] = [float(v.mean()), *np.quantile(v[idx].mean(1), [.025, .975]).tolist()]
    return dict(summary=outputs, elastic_minus=contrasts, records=records)


def main() -> None:
    """Run all locked comparisons on paired streams. No downloaded data or GPU."""
    if not __debug__:
        raise RuntimeError("Assertions required")
    records = []
    for seed in SEEDS:
        observations = stream(seed)
        runs = {p: episode(observations, p) for p in POLICIES}
        records.append(dict(seed=seed, runs=runs))
    outputs = summarize(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(outputs, allow_nan=False, separators=(",", ":"))+"\n")
    for method, stats in outputs["summary"].items():
        print(method, stats["joint"], stats["mean"]["successful"],
              {k: v["published"] for k, v in stats["cases"].items()})


if __name__ == "__main__":
    main()
