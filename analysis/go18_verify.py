"""Grade sealed Go18 histories, audit actual capacity decisions and reproduce the games."""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.go17_verify import audit_games, facts, game_record, layout_hash
from experiments import go18_feedback_growth as run
from mqr.go import GoBoard
from mqr.studies.go17_arena import play_series
from mqr.studies.go17_history import HELD_GROUPS, GoVectorEncoder, observations
from mqr.studies.go18_growth import (
    admission_rule,
    bank_id,
    check_floors,
    monitor,
    predict,
    restore_model,
    scores,
)
from mqr.studies.go18_teaching import CELLS, FACTS, ORDERS, SEEDS, reveal, teachable


def load(group: str, seed: int) -> dict:
    return json.loads((run.OUT / f"go18_{group}_{seed}.json").read_text())


def interval(values) -> dict:
    xs = list(values)
    if len(xs) != len(SEEDS):
        raise ValueError("The paired interval uses the eight independent training seeds")
    center = st.mean(xs)
    radius = 2.36462425159278 * st.stdev(xs) / math.sqrt(len(xs))
    return dict(mean=center, ci=[center - radius, center + radius], seeds=xs)


def audit_data(seed: int, stream: dict, formal: dict, train: dict) -> dict:
    layouts = load("layouts", seed)
    raw = {"prior": stream["prior"], "candidates": stream["pools"], "arena": torch.tensor(stream["starts"])}
    raw.update({"formal_" + k: v for k, v in formal.items()})
    for field, split in (("first", "admission"), ("confirm", "confirmation"), ("old", "old_gate")):
        raw[split] = torch.cat([r[field] for r in stream["panels"]])
    encoder = GoVectorEncoder(10, 306, projection_mode="identity")
    for split, arr in raw.items():
        pairs = defaultdict(list)
        ordered_layouts = []
        for row in arr.reshape(-1, 10).tolist():
            board = GoBoard(10, komi=5.5)
            for action in row:
                board.play(action)
            group, label = facts(row)
            # Independent reconstruction from the actual first occupied columns and arrival order.
            first_event = next(p for p in row if p % 10 < 3 or p % 10 >= 7)
            first_cue = next(p for p in row if 3 <= p % 10 < 7)
            order = (int(first_event % 10 >= 7), int(first_cue % 10 >= 5))
            h = group in HELD_GROUPS
            n = order == (1, 1)
            assert (h, n) == (
                split in ("formal_semantic", "formal_joint"),
                split in ("formal_temporal", "formal_joint"),
            )
            if split in ("prior", "old_gate", "formal_old"):
                assert group[0] == group[1] and order == (0, 0)
            key = layout_hash(board)
            if split.startswith("formal_"):
                ordered_layouts.append(key)
            visible = (
                tuple(board.legal_moves()),
                encoder.exact_features(board).numpy().tobytes(),
                observations(torch.tensor([row]))[0][0, -1].tolist(),
            )
            pairs[key].append((label, visible))
        assert sorted(pairs) == layouts[split]
        if split != "arena":
            assert all(
                len(p) == 2 and {p[0][0], p[1][0]} == {0, 1} and p[0][1] == p[1][1] for p in pairs.values()
            )
        assert ordered_layouts[::2] == ordered_layouts[1::2]
    _, rebuilt = run.design(seed, stream)
    selection = train["selection"]
    assert all(
        rebuilt[k] == selection[k] for k in ("rounds", "initial", "survivors", "candidates_per_window")
    )
    for w, pool in enumerate(stream["pools"]):
        used = {}
        for method, rows in selection["rounds"].items():
            ids = rows[w]["indices"]
            assert len(set(ids)) == 8
            used[method] = ids
            cells = Counter(tuple(facts(pool[k, 0].tolist())[0][:2]) for k in ids)
            expected = {(0, 0): 4, (1, 1): 4} if method == "diagonal" else {c: 2 for c in CELLS}
            assert cells == expected
        assert len(set(used["guided"]) & set(used["random"])) >= 4
    return {k: len(v) for k, v in layouts.items()}


def same_model(a: dict, b: dict) -> bool:
    return (
        a["active"] == b["active"]
        and a["state"].keys() == b["state"].keys()
        and all(
            torch.equal(v, b["state"][k]) if isinstance(v, torch.Tensor) else v == b["state"][k]
            for k, v in a["state"].items()
        )
    )


def grade(model, formal: dict, old) -> dict:
    sizes = [len(b.labels) for b in formal.values()]
    pred = predict(model, torch.cat([b.moves for b in formal.values()])).split(sizes)
    res = {k: scores(p, b.labels) for (k, b), p in zip(formal.items(), pred)}
    n = len(old.anchors)
    anchor = old.anchors.data.select(slice(0, n))
    signed = (2 * anchor.labels.float() - 1) * predict(model, anchor.moves)
    slack = signed.double() - old.floors[:n].double()
    assert not bool((slack < -1e-5).any())
    res["min_slack"] = float(slack.min()) if n else None
    return res


def pair_outcomes(model, formal: dict) -> dict:
    """Diagnose whether swapping only the queried event gives two right, equal, or two wrong actions."""
    outcomes = {}
    for name, batch in formal.items():
        labels = batch.labels.reshape(-1, 2).bool()
        if not bool((labels[:, 0] != labels[:, 1]).all()):
            raise ValueError("Formal pairs must have opposite referee answers")
        logits = predict(model, batch.moves).reshape(-1, 2)
        correct = ((logits > 0) == labels).sum(1)
        oriented = (logits * (2 * labels.double() - 1)).sum(1)
        outcomes[name] = dict(
            both_right=float((correct == 2).double().mean()),
            same_action=float((correct == 1).double().mean()),
            both_wrong=float((correct == 0).double().mean()),
            correct_order=float((oriented > 0).double().mean()),
        )
    return outcomes


def arm_cost(r: dict) -> dict:
    live, extra = r["updates"], r["extra"]
    rows = live + extra
    meters = [u["meter"] for u in rows] + [r["serving_meter"], r["held_meter"]]
    meters.extend(t["birth"]["meter"] for t in r["trials"])
    if r["fixed_birth"]:
        meters.append(r["fixed_birth"]["meter"])
    return dict(
        online_attempts=len(live),
        online_accepts=sum(x["accepted"] for x in live),
        online_step=st.mean(x["step_norm"] for x in live),
        extra_attempts=len(extra),
        extra_accepts=sum(x["accepted"] for x in extra),
        fit_uses=16 * len(rows),
        replay_reads=sum(x["replay_reads"] for x in rows),
        peak_normals=max(x["normal_bytes"] for x in rows),
        transient_accounted=r["accounted_trial_peak"],
        seconds=r["update_seconds"],
        macs=sum(m.get("affine_macs", 0) for m in meters),
        sites=sum(m.get("site_steps", 0) for m in meters),
        worker_mib=r["worker_high_water_kib"] / 1024,
        final_params=r["resource"]["allocated_params"],
        final_state=r["resource"]["state"],
        final_adam=r["resource"]["adam"],
    )


def audit_training(seed: int) -> dict:
    stream = run.restore(run.CACHE / f"stream-{seed}.pt")
    formal = run.restore(run.CACHE / f"formal-{seed}.pt")
    train = load("train", seed)
    layouts = audit_data(seed, stream, formal, train)
    test = {k: reveal(m) for k, m in formal.items()}
    priors = {k: run.restore(run.CACHE / f"prior-{k}-{seed}.pt") for k in ("single", "gru")}
    stages = {k: run.restore(run.CACHE / f"{k}-stages-{seed}.pt") for k in run.ARMS}
    result = {}
    for arm, (_, policy) in run.ARMS.items():
        r = train["arms"][arm]
        old = priors["gru" if policy == "gru" else "single"]
        final = run.restore(run.CACHE / f"{arm}-final-{seed}.pt")
        assert bank_id(final) == r["final_bank"] == r["initial_bank"] == bank_id(old)
        assert check_floors(final) == r["floor_check"] and r["floor_check"]["violations"] == 0
        assert r["unique_new_labels"] == 896 and len(r["updates"]) == 32
        assert all(
            w["feedback"] == 16 and w["anchors_checked"] == len(old.anchors) and w["min_old_slack"] >= -1e-5
            for w in r["updates"] + r["extra"]
        )
        record = stages[arm]
        curve = [grade(restore_model(s), test, old) for s in record["stages"]]
        assert len(curve) == 9 and curve[-1] == grade(final.model, test, old)
        if policy not in ("two", "gru"):
            assert same_model(record["stages"][0], stages["guided_one"]["stages"][0])
        trials = []
        publications = []
        if policy == "gate":
            assert len(r["extra"]) == 8 * len(r["trials"])
            for tr, states in zip(r["trials"], record["trials"], strict=True):
                block = tr["feedback"] // 128 - 1
                start = restore_model(record["stages"][2 * block])
                branches = {k: restore_model(s) for k, s in states.items()}
                _, metrics = monitor(
                    dict(start=start, **branches), stream["panels"][block], Counter(), old_prior=old.model
                )
                assert metrics == tr["metrics"] and tr["bank"] == bank_id(old)
                assert tr["birth"]["score_error"] <= 1e-6 and tr["birth"]["moments_ok"]
                # Independently check the finite bounds on each shadow snapshot.
                delta = {}
                for k, model in branches.items():
                    measured = grade(model, test, old)
                    assert measured["min_slack"] == tr["floors"][k]["min_slack"]
                    delta[k] = measured
                decision = admission_rule(metrics, metrics["old"]["prior"]["accuracy"], tr["floors"])
                assert decision == tr["decision"]
                selected = "grow" if decision["publish"] else "stay"
                assert same_model(record["stages"][2 * block + 2], states[selected])
                if decision["publish"]:
                    publications.append(tr["feedback"])
                trials.append(dict(feedback=tr["feedback"], decision=decision, formal=delta))
            assert publications == ([] if r["promoted"] is None else [r["promoted"]])
            matched = "guided_one" if arm.startswith("guided") else "random_one"
            for i, s in enumerate(record["stages"]):
                if r["promoted"] is None or i * 64 < r["promoted"]:
                    assert same_model(s, stages[matched]["stages"][i])
        first = next((i * 64 for i, c in enumerate(curve) if c["semantic"]["accuracy"] >= 0.8), None)
        old_scores = [c["old"]["accuracy"] for c in curve]
        drop = old_scores[0] - min(old_scores)
        joint = curve[-1]["semantic"]["accuracy"] >= 0.8 and old_scores[-1] >= 0.8 and drop <= 0.05
        result[arm] = dict(
            curve=curve,
            trials=trials,
            resources=arm_cost(r),
            first80=first,
            paid_first80=None if first is None else first + 96 * (first // 128),
            old_drop=drop,
            joint=joint,
            promoted=r["promoted"],
            pairs=pair_outcomes(final.model, test),
        )
    return dict(
        seed=seed, layouts=layouts, qualified={k: train["priors"][k]["strata"] for k in priors}, arms=result
    )


def audit_arena(seed: int) -> dict:
    raw = load("games", seed)
    starts = run.restore(run.CACHE / f"stream-{seed}.pt")["starts"]
    assert starts == raw["starts"]
    result = {}
    for arm in run.ARMS:
        result[arm] = {}
        for mode in ("frozen", "live"):
            learner = run.restore(run.CACHE / f"{arm}-final-{seed}.pt")
            series = raw["arms"][arm][mode]
            opportunities = audit_games(series, starts, learner.version)
            for game in series["games"]:
                for ply, _, _, _, taught, _ in game["decisions"]:
                    if taught:
                        assert teachable(game["moves"][ply - 10 : ply])
            replay = play_series(learner, starts, mode == "live", {}, feedback_filter=teachable)
            assert replay["games"] == series["games"] and replay["pending"] == series["pending"]
            assert [w["step_norm"] for w in replay["updates"]] == [w["step_norm"] for w in series["updates"]]
            assert check_floors(learner)["violations"] == 0
            result[arm][mode] = dict(**game_record(series), options=opportunities)
    return result


def reproduce_training(seed: int) -> dict:
    """Start from the public stream and compare every numerical receipt and saved branch weight."""

    def deterministic(value):
        if isinstance(value, dict):
            return {
                k: deterministic(v)
                for k, v in value.items()
                if k not in ("seconds", "update_seconds", "worker_high_water_kib")
            }
        if isinstance(value, list):
            return [deterministic(v) for v in value]
        return value

    stages = branches = 0
    with TemporaryDirectory(prefix=f"go18-{seed}-") as scratch:
        path = Path(scratch)
        run.train(seed, checkpoint_dir=path, results_dir=path)
        replay = json.loads((path / f"go18_train_{seed}.json").read_text())
        assert deterministic(replay) == deterministic(load("train", seed))
        for arm in run.ARMS:
            name = f"{arm}-stages-{seed}.pt"
            a, b = run.restore(run.CACHE / name), run.restore(path / name)
            for old, new in zip(a["stages"], b["stages"], strict=True):
                assert same_model(old, new)
                stages += 1
            for old, new in zip(a["trials"], b["trials"], strict=True):
                for key in ("stay", "grow"):
                    assert same_model(old[key], new[key])
                    branches += 1
    return dict(seed=seed, students=len(run.ARMS), stage_weights=stages, trial_branches=branches)


def worker(item):
    phase, seed = item
    torch.set_num_threads(1)
    if phase in ("grade", "all"):
        run.save(run.OUT / f"go18_grade_{seed}.json", audit_training(seed))
    if phase in ("games", "all"):
        run.save(run.OUT / f"go18_arena_audit_{seed}.json", audit_arena(seed))
    result = reproduce_training(seed) if phase in ("retrain", "all") else None
    print(f"{phase} verified seed={seed}", flush=True)
    return result


def identifiability() -> dict:
    """Enumerate an observationally equivalent shortcut on all training-support truth-table rows."""
    rows = Counter()
    disagreements = Counter()
    for left, right, q, z, event_order, cue_order in FACTS:
        hidden_bit = (left, right)[1 - q]
        held_semantic = (q, z, hidden_bit) in HELD_GROUPS
        held_chronology = (event_order, cue_order) not in ORDERS
        split = {
            (False, False): "seen",
            (True, False): "semantic",
            (False, True): "temporal",
            (True, True): "joint",
        }[held_semantic, held_chronology]
        truth = (left, right)[q] ^ z
        shortcut = truth ^ int(q != z and hidden_bit == z)
        rows[split] += 1
        disagreements[split] += int(truth != shortcut)
    assert dict(rows) == {"seen": 36, "semantic": 12, "temporal": 12, "joint": 4}
    assert dict(disagreements) == {"seen": 0, "semantic": 12, "temporal": 0, "joint": 4}
    return dict(states=dict(rows), disagree=dict(disagreements))


def summary() -> None:
    graded = [load("grade", s) for s in SEEDS]
    arenas = [load("arena_audit", s) for s in SEEDS]
    raw = [load("train", s) for s in SEEDS]
    distinct = set()
    for s in SEEDS:
        for values in load("layouts", s).values():
            assert len(values) == len(set(values)) and not distinct.intersection(values)
            distinct.update(values)
    arms = {}
    for a in run.ARMS:
        gs = [s["arms"][a] for s in graded]
        ends = {
            k: interval(v["curve"][-1][k]["accuracy"] for v in gs)
            for k in ("semantic", "temporal", "joint", "seen", "old")
        }
        games = {m: [x[a][m] for x in arenas] for m in ("frozen", "live")}
        proposals = [dict(seed=s["seed"], **tr) for s in graded for tr in s["arms"][a]["trials"]]
        arms[a] = dict(
            end=ends,
            curve={k: [interval(g["curve"][i][k]["accuracy"] for g in gs) for i in range(9)] for k in ends},
            first80=[g["first80"] for g in gs],
            paid_first80=[g["paid_first80"] for g in gs],
            joint=sum(g["joint"] for g in gs),
            old_drop=interval(g["old_drop"] for g in gs),
            promoted=[g["promoted"] for g in gs],
            proposals=proposals,
            pairs={k: {p: interval(g["pairs"][k][p] for g in gs) for p in gs[0]["pairs"][k]} for k in ends},
            resources={k: interval(g["resources"][k] for g in gs) for k in gs[0]["resources"]},
            games=games,
            live_diff=interval(x["margin"] - y["margin"] for x, y in zip(games["live"], games["frozen"])),
        )
    comparisons = {}
    for a, b in (
        ("guided_one", "random_one"),
        ("random_one", "diagonal_one"),
        ("guided_gate", "guided_one"),
        ("random_gate", "random_one"),
        ("guided_gate", "random_gate"),
        ("guided_gate", "guided_two"),
        ("guided_gate", "guided_all_labels"),
        ("guided_gate", "guided_gru"),
    ):
        comparisons[a + "-" + b] = {
            k: interval(x - y for x, y in zip(arms[a]["end"][k]["seeds"], arms[b]["end"][k]["seeds"]))
            for k in arms[a]["end"]
        }
        for m in ("frozen", "live"):
            comparisons[a + "-" + b][m + "_margin"] = interval(
                x["margin"] - y["margin"] for x, y in zip(arms[a]["games"][m], arms[b]["games"][m])
            )
    teaching = {
        policy: {
            k: interval(st.mean(w[k] for w in s["selection"]["rounds"][policy]) for s in raw)
            for k in ("separated", "disagreement")
        }
        for policy in ("guided", "random", "diagonal")
    }
    run.save(
        run.OUT / "go18_summary.json",
        dict(
            seeds=SEEDS,
            layouts=len(distinct),
            hypotheses=[raw[0]["selection"]["initial"], raw[0]["selection"]["survivors"]],
            support_check=identifiability(),
            counts={k: sum(s["layouts"][k] for s in graded) for k in graded[0]["layouts"]},
            teaching=teaching,
            arms=arms,
            comparisons=comparisons,
            games_verified=sum(g["games"] for a in arms.values() for ms in a["games"].values() for g in ms),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("grade", "games", "retrain", "summary", "all"), default="all")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage != "summary":
        with ProcessPoolExecutor(args.workers) as pool:
            repeats = list(pool.map(worker, [(args.stage, s) for s in SEEDS]))
        if args.stage in ("retrain", "all"):
            run.save(run.OUT / "go18_reproduction.json", repeats)
    if args.stage in ("summary", "all"):
        summary()
