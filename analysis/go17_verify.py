"""Replay Go17 evidence and aggregate paired estimates over independent training seeds."""

from __future__ import annotations

import hashlib
import json
import math
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import go17_growth as run
from mqr.go import GoBoard
from mqr.studies.go17_arena import openings, options, play_series
from mqr.studies.go17_history import HELD_GROUPS, SEEDS, TASKS
from mqr.studies.go17_ring import ARMS


def load(kind, seed):
    return json.loads((run.OUT / f"go17_{kind}_{seed}.json").read_text())


def paired(values):
    xs = list(values)
    assert len(xs) == len(SEEDS)
    mean = st.mean(xs)
    half = 2.5705818356363 * st.stdev(xs) / math.sqrt(len(xs))
    return dict(mean=mean, ci=[mean - half, mean + half], seeds=xs)


def auc(values):
    return (sum(values) - 0.5 * (values[0] + values[-1])) / (len(values) - 1)


def hitting(values):
    return next((i * 16 for i, x in enumerate(values) if x >= 0.8), None)


def facts(moves):
    upper, lower = (range(3), range(7, 10))
    areas = (upper, lower, (3, 4), (5, 6))
    first = [next((a for a in moves if a < 100 and a % 10 in columns), None) for columns in areas]
    if None in first:
        return None
    a, b, selector, invert = (int(x // 10 >= 5) for x in first)
    chosen = (a, b)[selector]
    return (selector, invert, (b, a)[selector]), int(chosen != invert)


def layout_hash(board):
    return hashlib.sha256(bytes(x + 1 for x in board.board)).hexdigest()


def audit_pairs(data, receipt):
    splits = {
        "mechanism_train": data["mechanism"],
        "mechanism_held": [data["hold"]],
        "mechanism_source": [data["source"]],
        "stream_test": list(data["test"].values()),
        "stream_train": [w for stage in data["stream"] for w in stage],
    }
    for split, batches in splits.items():
        found = []
        for batch in batches:
            matches = {}
            for moves, y in zip(batch.moves.tolist(), batch.labels.tolist()):
                group, target = facts(moves)
                assert target == y
                if split.startswith("mechanism"):
                    assert (group in HELD_GROUPS) == (split == "mechanism_held")
                b = GoBoard(10, komi=5.5)
                for a in moves:
                    b.play(a)
                key = layout_hash(b)
                visible = (b.to_play, b.consecutive_passes, moves[-1], tuple(b.legal_moves()))
                matches.setdefault(key, []).append((y, visible))
            for key, pair in matches.items():
                assert len(pair) == 2 and pair[0][0] != pair[1][0] and pair[0][1] == pair[1][1]
                found.append(key)
        assert sorted(found) == receipt["layouts"][split]


def independent_margin(stones):
    """Independent empty-component area count, with 5.5 komi for White."""
    score = sum(stones) - 5.5
    unseen = {p for p, x in enumerate(stones) if x == 0}
    while unseen:
        todo = [unseen.pop()]
        size = 0
        boundary = set()
        while todo:
            p = todo.pop()
            size += 1
            r, c = divmod(p, 10)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if not (0 <= rr < 10 and 0 <= cc < 10):
                    continue
                n = 10 * rr + cc
                if stones[n]:
                    boundary.add(stones[n])
                elif n in unseen:
                    unseen.remove(n)
                    todo.append(n)
        if len(boundary) == 1:
            score += size * next(iter(boundary))
    return score


def audit_games(series, starts, version, *, history_answer=None):
    cursor = pending = 0
    options_available = 0
    for i, g in enumerate(series["games"]):
        b = GoBoard(10, komi=5.5)
        assert g["opening"] == i // 2 and g["color"] == (1 if i % 2 == 0 else -1)
        opening = starts[i // 2]
        assert g["moves"][:len(opening)] == opening
        turns = {r[0]: r for r in g["decisions"]}
        feedback = 0
        for ply, a in enumerate(g["moves"]):
            if ply >= len(opening) and b.to_play == g["color"]:
                _, v, pick, move, used, label = turns.pop(ply)
                assert v == version and a == move
                candidates, _ = options(b, 0)
                options_available += int(100 not in candidates)
                chosen = candidates[pick]
                assert a == (candidates[1 - pick] if chosen == 100 else chosen)
                if history_answer is not None:
                    assert label == (history_answer(b.move_history) if 100 not in candidates else None)
                if label is not None:
                    if history_answer is None:
                        assert facts(b.move_history[-10:])[1] == label
                    assert pick == int(a >= 50)
                if used:
                    assert label is not None
                    pending += 1
                    feedback += 1
                    if pending == 16:
                        step = series["updates"][cursor]
                        assert (step["game"], step["ply"], step["pre_version"]) == (i, ply, v)
                        version = step["version"]
                        pending = 0
                        cursor += 1
            b.play(a)
        assert not turns and b.game_over and b.consecutive_passes == 2
        assert g["moves"][-2:] == [100, 100] and feedback == g["feedback"]
        margin = independent_margin(b.board) * g["color"]
        assert g["margin"] == margin and g["win"] == int(margin > 0)
    assert len(series["games"]) == 2 * len(starts) and pending == series["pending"] and cursor == len(series["updates"])
    return options_available


def audit_seed(seed):
    torch.set_num_threads(1)
    data = run.restore(run.CACHE / f"data-{seed}.pt")
    audit_pairs(data, load("pairs", seed))
    stream = load("stream", seed)["arms"]
    raw = load("games", seed)
    assert raw["openings"] == openings(seed)
    regenerated = 0
    floors = {}
    choices = {}
    for a in ARMS:
        arm = stream[a]
        assert len(arm["windows"]) == 32 and sum(x["feedback"] for x in arm["windows"]) == 512
        assert all((w["step_norm"] > 0) == w["accepted"] for w in arm["windows"])
        learner = run.restore(run.CACHE / f"{a}-{seed}.pt")
        with torch.no_grad():
            k = len(learner.anchors)
            samples = learner.anchors.data.select(slice(0, k))
            margins = (2 * samples.labels.float() - 1) * learner.model(samples.moves) if k else torch.zeros(0)
            floors[a] = dict(count=k, violations=int((margins < learner.floors[:k] - 1e-5).sum()))
        assert floors[a]["violations"] == 0
        assert run.evaluate(learner.model, data["test"]) == arm["stages"][-1]["curve"][-1]
        assert len({tuple(row["task"] for row in v["stages"]) for v in stream.values()}) == 1
        choices[a] = {}
        for mode in ("frozen", "live"):
            s = raw["arms"][a][mode]
            choices[a][mode] = audit_games(s, raw["openings"], arm["version"])
            again = play_series(
                run.restore(run.CACHE / f"{a}-{seed}.pt"), raw["openings"], mode == "live", data["test"]
            )
            assert all(again[key] == s[key] for key in ("games", "pending", "final_holdout"))
            assert [u["step_norm"] for u in again["updates"]] == [u["step_norm"] for u in s["updates"]]
            regenerated += len(s["games"])
    d, p = stream["growth"], stream["pool"]
    assert d["weight_hash"] == p["weight_hash"] and d["stages"] == p["stages"]
    for w, v in zip(d["windows"], p["windows"]):
        assert all(
            w[k] == v[k]
            for k in ("meter", "step_norm", "train_rings", "accepted", "normals", "finite_checks")
        )
    assert d["birth"]["meter"] == p["birth"]["meter"]
    assert sum(w["new_gradient_site_steps"] for w in d["windows"]) == sum(
        w["new_gradient_site_steps"] for w in stream["scheduled"]["windows"]
    )
    supplementary = load("diagnosis", seed)
    for t, views in supplementary["retention"].items():
        original = next(entry["curve"] for entry in d["stages"] if entry["task"] == t)
        assert views["guard"]["curve"] == original
    return dict(
        seed=seed,
        pairs=sum(len(v) for v in load("pairs", seed)["layouts"].values()),
        games_regenerated=regenerated,
        floors=floors,
        two_legal_choices=choices,
    )


def transfer_record(r):
    first = {}
    for stage in r["stages"]:
        t = stage["task"]
        first.setdefault(t, [row[t] for row in stage["curve"]])
    keys = "CD"
    end = r["stages"][-1]["curve"][-1]
    peaks = {}
    drops = {}
    for old in "AB":
        start = next(i for i, x in enumerate(r["stages"]) if x["task"] == old)
        top = max(x[old] for x in r["stages"][start]["curve"])
        worst = 0.0
        for stage in r["stages"][start + 1 :]:
            for point in stage["curve"][1:]:
                worst = max(worst, top - point[old])
                top = max(top, point[old])
        peaks[old], drops[old] = top, worst
    hit = {t: hitting(first[t]) for t in keys}
    return dict(
        first=first,
        fresh=r["fresh"],
        unrelated=r["unrelated"],
        hit=hit,
        end=end,
        drops=drops,
        joint=all(hit[t] is not None for t in keys)
        and all(peaks[t] >= 0.8 and end[t] >= 0.8 and drops[t] <= 0.05 for t in "AB"),
    )


def work(r):
    ws = r["windows"]
    res = r["resources"]
    birth = (r["birth"] or {}).get("meter", {})
    return dict(
        attempts=len(ws),
        accepted=sum(w["accepted"] for w in ws),
        step=st.mean(w["step_norm"] for w in ws),
        active_constraints=sum(w["active_constraints"] > 0 for w in ws),
        normals_peak=max(w["normal_bytes"] for w in ws),
        shadow_peak=max(w["shadow_tensor_bytes"] for w in ws),
        sites=sum(w["meter"]["site_steps"] for w in ws) + birth.get("site_steps", 0),
        macs=sum(w["meter"]["affine_macs"] for w in ws) + birth.get("affine_macs", 0),
        new_gradient_sites=sum(w["new_gradient_site_steps"] for w in ws),
        replay_gradient_sites=sum(w["replay_gradient_site_steps"] for w in ws),
        normal_backwards=sum(w["normals"] for w in ws),
        finite_checks=sum(w["finite_checks"] for w in ws),
        replay_reads=sum(w["replay_reads"] for w in ws),
        update_seconds=sum(w["seconds"] for w in ws),
        persistent=sum(res[k] for k in ("parameters", "fixed_buffers", "state", "adam", "replay", "anchors")),
        rss_worker_mib=r["worker_high_water_kib"] / 1024,
    )


def game_record(s):
    gs = s["games"]
    trained = sum(g["feedback"] for g in gs)
    eligible = [d for g in gs for d in g["decisions"] if d[5] is not None]
    return dict(
        games=len(gs),
        wins=sum(g["win"] for g in gs),
        margin=st.mean(g["margin"] for g in gs),
        plies=sum(len(g["moves"]) for g in gs),
        pass_limit=sum(g["at_pass_limit"] for g in gs),
        feedback=trained,
        attempts=len(s["updates"]),
        accepted=sum(w["accepted"] for w in s["updates"]),
        step_sum=sum(w["step_norm"] for w in s["updates"]),
        post_changed=sum(g["post_changed"] for g in gs),
        post_eligible=sum(g["post_eligible"] for g in gs),
        post_hits=sum(g["post_hits"] for g in gs),
        post_old_hits=sum(g["post_old_hits"] for g in gs),
        post_turns=sum(g["post_turns"] for g in gs),
        pending=s["pending"],
        decisions=s["inference_ms"]["n"],
        p95_ms=s["inference_ms"]["p95"],
        answer_hits=sum(d[2] == d[5] for d in eligible),
        answer_count=len(eligible),
        end=s["final_holdout"],
    )


def main():
    with ProcessPoolExecutor(6) as pool:
        audits = list(pool.map(audit_seed, SEEDS))
    all_layouts = set()
    for seed in SEEDS:
        extra = load("diagnosis", seed)["coverage"]["layouts"]
        raw = load("games", seed)
        arena = []
        for opening in raw["openings"]:
            b = GoBoard(10)
            for a in opening:
                b.play(a)
            arena.append(layout_hash(b))
        for items in list(load("pairs", seed)["layouts"].values()) + list(extra.values()) + [arena]:
            assert len(set(items)) == len(items) and not all_layouts.intersection(items)
            all_layouts.update(items)
    mech = [load("mechanism", s)["arms"] | load("routes", s)["arms"] for s in SEEDS]
    ms = {}
    for arm in mech[0]:
        ms[arm] = {
            key: paired(r[arm][split][metric] for r in mech)
            for key, split, metric in (
                ("seen", "source", "full"),
                ("novel", "hold", "full"),
                ("cut", "hold", "cut"),
            )
        }
        ms[arm]["cut_loss"] = paired(r[arm]["hold"]["full"] - r[arm]["hold"]["cut"] for r in mech)
        ms[arm]["cross_gain"] = [paired(r[arm]["cross_gain"][j] for r in mech) for j in range(2)]
    primary = paired(r["coupled"]["hold"]["full"] - r["independent"]["hold"]["full"] for r in mech)
    streams = [load("stream", s)["arms"] for s in SEEDS]
    arenas = [load("games", s)["arms"] for s in SEEDS]
    out = {}
    for arm in ARMS:
        trs = [transfer_record(r[arm]) for r in streams]
        costs = [work(r[arm]) for r in streams]
        games = {mode: [game_record(r[arm][mode]) for r in arenas] for mode in ("frozen", "live")}
        tr = {}
        for t in "CD":
            tr[t] = {}
            for source in ("first", "fresh", "unrelated"):
                curves = [x[source][t] for x in trs]
                tr[t][source] = dict(
                    curve=[paired(y[k] for y in curves) for k in range(5)],
                    hitting=[hitting(y) for y in curves],
                    auc=paired(auc(y) for y in curves),
                )
            tr[t]["auc_minus_fresh"] = paired(auc(x["first"][t]) - auc(x["fresh"][t]) for x in trs)
            tr[t]["auc_minus_unrelated"] = paired(auc(x["first"][t]) - auc(x["unrelated"][t]) for x in trs)
        out[arm] = dict(
            transfer=tr,
            end={t: paired(x["end"][t] for x in trs) for t in TASKS},
            drops={t: paired(x["drops"][t] for x in trs) for t in "AB"},
            joint=sum(x["joint"] for x in trs),
            costs={k: paired(x[k] for x in costs) for k in costs[0]},
            initial=streams[0][arm]["initial_resource"],
            final=streams[0][arm]["resources"],
            birth=[(r[arm]["birth"] or {}).get("after_feedback") for r in streams],
            birth_score_max=max((r[arm]["birth"] or {}).get("score_error", 0) for r in streams),
            games=games,
            game_live_minus_frozen=paired(
                l["margin"] - f["margin"] for l, f in zip(games["live"], games["frozen"])
            ),
        )
    comparisons = {}
    for ref in ("single", "coupled", "independent", "pool", "scheduled", "gru"):
        d, b = out["growth"], out[ref]
        comparisons[ref] = {
            mode: paired(x["margin"] - y["margin"] for x, y in zip(d["games"][mode], b["games"][mode]))
            for mode in ("frozen", "live")
        }
        for t in "CD":
            comparisons[ref][t + "_auc"] = paired(
                x - y
                for x, y in zip(
                    d["transfer"][t]["first"]["auc"]["seeds"], b["transfer"][t]["first"]["auc"]["seeds"]
                )
            )
    diags = [load("diagnosis", s) for s in SEEDS]
    coverage = {}
    effects = {}
    for arm in ("coupled", "independent"):
        coverage[arm] = {
            v: {
                key: [paired(r["coverage"]["arms"][arm][v][j][key] for r in diags) for j in range(5)]
                for key in ("novel", "seen")
            }
            for v in ("mixed", "seen_only")
        }
        effects[arm] = paired(
            r["coverage"]["arms"][arm]["mixed"][-1]["novel"]
            - r["coverage"]["arms"][arm]["seen_only"][-1]["novel"]
            for r in diags
        )
    protection = {}
    for t in "CD":
        protection[t] = {}
        for variant in ("guard", "replay", "free"):
            vs = [s["retention"][t][variant] for s in diags]
            protection[t][variant] = dict(
                end={k: paired(v["curve"][-1][k] for v in vs) for k in TASKS},
                step=paired(v["step"] for v in vs),
                violations=sum(v["violations"] for v in vs),
                anchors=sum(v["old_anchors"] for v in vs),
            )
        protection[t]["replay_minus_guard"] = paired(
            s["retention"][t]["replay"]["curve"][-1][t] - s["retention"][t]["guard"]["curve"][-1][t]
            for s in diags
        )
    run.save(
        run.OUT / "go17_summary.json",
        dict(
            seeds=SEEDS,
            audits=audits,
            distinct_layouts=len(all_layouts),
            mechanism=ms,
            coupled_minus_independent=primary,
            mechanism_pass=ms["coupled"]["novel"]["mean"] >= 0.8
            and primary["mean"] >= 0.05
            and primary["ci"][0] > 0
            and ms["coupled"]["cut_loss"]["mean"] >= 0.05
            and ms["coupled"]["cut_loss"]["ci"][0] > 0,
            arms=out,
            growth_comparisons=comparisons,
            coverage=coverage,
            coverage_effect=effects,
            protection=protection,
        ),
    )
    print(
        "Verified",
        sum(a["games_regenerated"] for a in audits),
        "complete model-regenerated games and",
        sum(a["pairs"] for a in audits),
        "main opposite-answer pairs.",
    )


if __name__ == "__main__":
    main()
