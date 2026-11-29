"""Audit Go19 intervention geometry, score sealed checkpoints and reproduce the complete matches."""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.go17_verify import audit_games, game_record, layout_hash
from analysis.go18_verify import interval
from experiments import go19_interventions as run
from mqr.go import GoBoard
from mqr.go_agent import GoVectorEncoder
from mqr.studies.go18_growth import bank_id, check_floors, predict
from mqr.studies.go19_learning import RoleStudent, growth_decision, panel, qualification
from mqr.studies.go19_roles import (
    ADMIT,
    CELLS,
    IDENTITY,
    QUALIFY,
    READOUT_SEEDS,
    SEALED,
    SEEDS,
    TRAIN,
    WIDTH,
    teaching_windows,
)


def load(group: str, seed: int) -> dict:
    return json.loads((run.OUT / f"go19_{group}_{seed}.json").read_text())


def physical(p: int) -> int:
    return (0, 0, 0, 2, 2, 3, 3, 1, 1, 1)[p % 10]


def independent_facts(row: list[int]):
    mapping = tuple(physical(p) for p in row[:4])
    first = [next((p for p in row[4:] if p < 100 and physical(p) == s), None) for s in mapping]
    if None in first:
        return mapping, None
    a, b, q, z = [int(p // 10 >= 5) for p in first]
    return mapping, (q, z, (a, b)[q], (b, a)[q])


def live_answer(moves):
    _, bits = independent_facts(moves[:4] + moves[-10:])
    return None if bits is None else int(bits[2] != bits[1])


def same_model(a, b) -> bool:
    return (
        (a.active, a.arm, a.aligned) == (b.active, b.arm, b.aligned)
        and a.state_dict().keys() == b.state_dict().keys()
        and all(torch.equal(t, b.state_dict()[k]) for k, t in a.state_dict().items())
    )


def audit_inputs(seed: int, stream: dict, formal: dict) -> dict:
    starts = run.restore(run.CACHE / f"starts-{seed}.pt")
    layouts = load("layouts", seed)
    data = {
        "prior": (stream["prior"], (IDENTITY,)),
        "teaching": (stream["teaching"], TRAIN),
        "arena": (torch.tensor(starts), TRAIN + SEALED),
    }
    for i, (new, old) in enumerate(stream["qualifications"]):
        data[f"qualification_{i}"] = (new, QUALIFY)
        data[f"qualification_old_{i}"] = (old, (IDENTITY,))
    for k, v in stream["admission"].items():
        data["admission_" + k] = (v, (IDENTITY,) if k == "old" else ADMIT)
    data.update(
        {
            "formal_" + k: (v, {"sealed": SEALED, "seen": TRAIN, "old": (IDENTITY,)}[k])
            for k, v in formal.items()
        }
    )
    enc = GoVectorEncoder(10, 306, projection_mode="identity")
    for split, (array, allowed) in data.items():
        groups = defaultdict(dict)
        ordered = []
        counts = Counter()
        for row in array.reshape(-1, WIDTH).tolist():
            m, bits = independent_facts(row)
            q, z, a, u = bits
            assert m in allowed
            if allowed == (IDENTITY,):
                assert q == z
            counts[(m, q, z)] += 1
            g = GoBoard(10, komi=5.5)
            for move in row:
                g.play(move)
            assert g.board.count(0) == 86
            key = layout_hash(g)
            ordered.append((key, a, u))
            assert (a, u) not in groups[key]
            visible = (g.position_key(), tuple(g.legal_moves()), enc.exact_features(g).numpy().tobytes())
            groups[key][a, u] = (row, visible)
        assert sorted(groups) == sorted(layouts[split])
        if split == "arena":
            assert len(starts) == 8 and sum(independent_facts(x)[0] in SEALED for x in starts) == 4
            assert {i % 2 for i, x in enumerate(starts) if independent_facts(x)[0] in SEALED} == {0, 1}
            continue
        if split != "prior":
            for j, (key, a, u) in enumerate(ordered):
                assert key == ordered[4 * (j // 4)][0] and (a, u) == CELLS[j % 4]
        for group in groups.values():
            assert set(group) == set(CELLS)
            base, visible = group[0, 0]
            m, (q, z, _, _) = independent_facts(base)
            for (a, u), (row, observation) in group.items():
                assert row[:4] == base[:4] and row[-2:] == base[-2:] and observation == visible
                for role, toggle in ((q, a), (1 - q, u), (2, 0), (3, 0)):
                    loc = [i for i in range(4, 12) if physical(base[i]) == m[role]]
                    assert len(loc) == 2 and (loc[1] - loc[0]) % 2 == 0
                    assert [row[i] for i in loc] == [base[i] for i in (loc[::-1] if toggle else loc)]
        if split != "prior":
            # The exact last feature and addressed site cannot encode the four distinct histories.
            rows = array.reshape(-1, WIDTH)
            for aligned in (False, True):
                x, sites, *_ = RoleStudent(seed, "single", aligned=aligned).history_inputs(rows)
                for end in (x[:, -1], sites[:, -1, None]):
                    folded = end.reshape(-1, 4, end.shape[-1])
                    assert torch.equal(folded, folded[:, :1].expand_as(folded))
        if (
            split.startswith("formal_")
            or split.startswith("admission_")
            or split.startswith("qualification_")
        ):
            expected = {(m, q, z) for m in allowed for q, z in CELLS if len(allowed) > 1 or q == z}
            assert set(counts) == expected and len(set(counts.values())) == 1
    grouped = teaching_windows(stream["teaching"], True)
    scatter = teaching_windows(stream["teaching"], False)
    for g, s in zip(grouped.split(4), scatter.split(4), strict=True):
        assert sorted(map(tuple, g.reshape(-1, WIDTH).tolist())) == sorted(
            map(tuple, s.reshape(-1, WIDTH).tolist())
        )
    return {k: len(v) for k, v in layouts.items()}


def grade(model, formal: dict) -> dict:
    result = {}
    for key, data in formal.items():
        result[key] = panel({"student": model}, data)["student"]
        # Cross-check both pair rates from the public histories and an independent referee.
        actions = (predict(model, data.reshape(-1, WIDTH)) > 0).reshape(-1, 4).tolist()
        hits = Counter()
        for rows, act in zip(data.tolist(), actions, strict=True):
            truth = [live_answer(row) for row in rows]
            ok = [a == y for a, y in zip(act, truth, strict=True)]
            hits["invariant_hits"] += int(ok[0] and ok[1]) + int(ok[2] and ok[3])
            hits["flip_hits"] += int(ok[0] and ok[2]) + int(ok[1] and ok[3])
            hits["hits"] += sum(ok)
            hits["four"] += all(ok)
        assert all(result[key][k] == hits[k] for k in ("invariant_hits", "flip_hits", "hits"))
        assert result[key]["all_four"] == hits["four"] / len(data)
    return result


def validate_seed(seed: int) -> dict:
    stream = run.restore(run.CACHE / f"stream-{seed}.pt")
    formal = run.restore(run.CACHE / f"formal-{seed}.pt")
    layouts = audit_inputs(seed, stream, formal)
    raw = load("train", seed)
    control_arm = "conditional_pair" if seed in READOUT_SEEDS else "role_pair"
    control = run.restore(run.CACHE / f"{control_arm}-{seed}.pt")
    result = {}
    for arm, config in run.arms_for(seed).items():
        saved = run.restore(run.CACHE / f"{arm}-{seed}.pt")
        kind = run.prior_kind(arm)
        prior = run.restore(run.CACHE / f"prior-{kind}-{seed}.pt")
        stages = saved["stages"]
        r = raw["arms"][arm]
        end = saved["final"]
        assert len(stages) == 6 and same_model(end.model, stages[-1])
        assert bank_id(prior) == bank_id(end) == r["bank"] and check_floors(end) == r["floors"]
        assert bank_id(prior) == raw["old"][kind]["bank"]
        olds = prior.anchors.data.select(slice(0, len(prior.anchors)))
        for model in stages:
            margin = (2 * olds.labels.float() - 1) * predict(model, olds.moves)
            assert bool((margin.double() - prior.floors[: len(olds)].double() >= -1e-5).all())
        assert len(r["updates"]) == 40 and r["new_teaching"] == 640 and r["monitoring"] == 352
        assert all(
            u["min_old_slack"] >= -1e-5
            and (u["step_norm"] > 0) == u["accepted"]
            and u["new_gradient_site_steps"] == 16 * 10 * 4 * u["train_rings"]
            for u in r["updates"] + r["shadow"]
        )
        checks = []
        for stage, (new, old), receipt in zip(
            stages[3:5], stream["qualifications"], r["qualification"], strict=True
        ):
            ns = panel({"single": stage}, new)
            os = panel({"single": stage, "prior": prior.model}, old)
            assert (ns, os) == (receipt["new"], receipt["old"])
            assert qualification(ns, os, receipt["floors"]) == receipt["verdict"]
            checks.append(receipt["verdict"]["passed"])
        admission = r["admission"]
        tested = config[-1] == "gate" and all(checks)
        assert admission["tested"] == tested and (saved["branches"] is not None) == tested
        assert len(r["shadow"]) == (8 if tested else 0)
        alt = None
        if tested:
            br = saved["branches"]
            assert same_model(br["start"], stages[4]) and same_model(br["stay"], control["final"].model)
            ms = {
                k: panel(br if k != "old" else dict(**br, prior=prior.model), v)
                for k, v in stream["admission"].items()
            }
            assert (
                ms == admission["panels"] and growth_decision(ms, admission["floors"]) == admission["verdict"]
            )
            assert admission["bank"] == bank_id(prior)
            assert admission["birth"]["score_error"] <= 1e-6 and admission["birth"]["moments_ok"]
            for k in ("stay", "grow"):
                margins = (2 * olds.labels.float() - 1) * predict(br[k], olds.moves)
                slack = margins.double() - prior.floors[: len(olds)].double()
                assert slack.min().item() == admission["floors"][k]["min_slack"] and not bool(
                    (slack < -1e-5).any()
                )
            assert same_model(end.model, br["grow" if admission["published"] else "stay"])
            alt = {k: grade(br[k], formal) for k in ("stay", "grow")}
        if config[-1] == "gate":
            assert all(same_model(a, b) for a, b in zip(stages[:5], control["stages"][:5], strict=True))
            if not admission["published"]:
                assert same_model(end.model, control["final"].model)
        curves = [grade(model, formal) for model in stages]

        def passes(c):
            v = c["sealed"]
            return min(v["invariant"], v["flip"]) >= 0.80

        first = next((i * 128 for i, c in enumerate(curves) if passes(c)), None)
        olds = [c["old"]["accuracy"] for c in curves]
        worst_drop = olds[0] - min(olds)
        all_maps = all(min(v["invariant"], v["flip"]) >= 0.8 for v in curves[-1]["sealed"]["maps"].values())
        stable = all(checks) and all_maps and worst_drop <= 0.05 and olds[-1] >= 0.80
        untrained = RoleStudent(
            seed, "gru" if kind == "gru" else "single", aligned=config[0], conditional=kind == "conditional"
        )
        result[arm] = dict(
            curves=curves,
            untrained=grade(untrained, formal)["sealed"],
            first80=first,
            qualifications=checks,
            old_drop=worst_drop,
            all_maps=all_maps,
            stable=stable,
            tested=tested,
            published=admission["published"],
            alternative=alt,
        )
    return dict(layouts=layouts, arms=result)


def check_games(seed: int) -> dict:
    starts = run.restore(run.CACHE / f"starts-{seed}.pt")
    raw = load("games", seed)
    out = {}
    for arm in run.arms_for(seed):
        out[arm] = {}
        for mode in ("frozen", "live"):
            learner = run.restore(run.CACHE / f"{arm}-{seed}.pt")["final"]
            series = raw[arm][mode]
            decisions = audit_games(series, starts, learner.version, history_answer=live_answer)
            for game in series["games"]:
                if independent_facts(game["moves"][:WIDTH])[0] in SEALED:
                    assert game["feedback"] == 0
            replay = run.play(learner, starts, mode == "live")
            assert replay["games"] == series["games"] and replay["pending"] == series["pending"]
            assert [x["step_norm"] for x in replay["updates"]] == [x["step_norm"] for x in series["updates"]]
            assert not check_floors(learner)["violations"]
            sealed = [g["win"] for g in series["games"] if independent_facts(g["moves"][:WIDTH])[0] in SEALED]
            out[arm][mode] = dict(
                **game_record(series), choices=decisions, sealed_wins=sum(sealed), sealed_games=len(sealed)
            )
    return out


def reproduce(seed: int) -> dict:
    def numerical(value):
        if isinstance(value, dict):
            return {k: numerical(v) for k, v in value.items() if k != "seconds"}
        if isinstance(value, list):
            return [numerical(v) for v in value]
        return value

    count = branches = 0
    with TemporaryDirectory(prefix=f"go19-{seed}-") as temp:
        path = Path(temp)
        run.train(seed, directory=path, results=path)
        assert numerical(json.loads((path / f"go19_train_{seed}.json").read_text())) == numerical(
            load("train", seed)
        )
        for arm in run.arms_for(seed):
            name = f"{arm}-{seed}.pt"
            a, b = run.restore(path / name), run.restore(run.CACHE / name)
            assert same_model(a["final"].model, b["final"].model)
            for x, y in zip(a["stages"], b["stages"], strict=True):
                assert same_model(x, y)
                count += 1
            if a["branches"]:
                for k in a["branches"]:
                    assert same_model(a["branches"][k], b["branches"][k])
                    branches += 1
    return dict(stages=count, trial_snapshots=branches, students=len(run.arms_for(seed)))


def worker(args):
    phase, seed = args
    torch.set_num_threads(1)
    for name, fn in (("grade", validate_seed), ("gameaudit", check_games), ("repeat", reproduce)):
        if phase in (name, "all"):
            run.save(run.OUT / f"go19_{name}_{seed}.json", fn(seed))
    print(f"{phase} verified {seed}", flush=True)


MEASURES = ("accuracy", "invariant", "flip", "all_four", "irrelevant_changes", "reversed", "loss")


def summarize_cohort(seeds) -> dict:
    grades = [load("grade", s) for s in seeds]
    trials = [load("train", s) for s in seeds]
    games = [load("gameaudit", s) for s in seeds]
    arms = {}
    for arm in run.arms_for(seeds[0]):
        vals = [g["arms"][arm] for g in grades]
        raw = [g["arms"][arm] for g in trials]
        curves = {
            k: [{m: interval(v["curves"][i][k][m] for v in vals) for m in MEASURES} for i in range(6)]
            for k in ("sealed", "seen", "old")
        }
        maps = {
            k: {m: interval(v["curves"][-1]["sealed"]["maps"][k][m] for v in vals) for m in MEASURES}
            for k in vals[0]["curves"][-1]["sealed"]["maps"]
        }
        resources = []
        for t in raw:
            us, extra = t["updates"], t["shadow"]
            resources.append(
                dict(
                    attempts=len(us),
                    accepted=sum(w["accepted"] for w in us),
                    mean_step=st.mean(w["step_norm"] for w in us),
                    extra=len(extra),
                    extra_accepted=sum(w["accepted"] for w in extra),
                    feedback=t["new_teaching"],
                    monitoring=t["monitoring"],
                    fit_uses=t["actual_training_uses"],
                    macs=t["affine_macs"],
                    peak=t["accounted_peak"],
                    seconds=t["seconds"],
                    params=t["resources"]["allocated_params"],
                    state=t["resources"]["state"],
                    adam=t["resources"]["adam"],
                    active=sum(w["active_constraints"] > 0 for w in us),
                    norm_bytes=max(w["normal_bytes"] for w in us + extra),
                )
            )
        arenas = {m: [g[arm][m] for g in games] for m in ("frozen", "live")}
        details = []
        for seed, v, t in zip(seeds, vals, raw):
            if v["tested"]:
                details.append(dict(seed=seed, decision=t["admission"]["verdict"], branches=v["alternative"]))
        arms[arm] = dict(
            curves=curves,
            maps=maps,
            untrained={k: interval(v["untrained"][k] for v in vals) for k in MEASURES},
            qualified=[all(v["qualifications"]) for v in vals],
            quali_steps=[v["qualifications"] for v in vals],
            first80=[v["first80"] for v in vals],
            stable=[v["stable"] for v in vals],
            all_maps=[v["all_maps"] for v in vals],
            old_drop=interval(v["old_drop"] for v in vals),
            trials=details,
            published=[v["published"] for v in vals],
            resources={k: interval(r[k] for r in resources) for k in resources[0]},
            games=arenas,
            margin_change=interval(
                x["margin"] - y["margin"] for x, y in zip(arenas["live"], arenas["frozen"])
            ),
        )
    comparisons = {}
    pairs = (
        (
            ("conditional_pair", "role_pair"),
            ("conditional_pair", "conditional_group"),
            ("conditional_gate", "conditional_pair"),
        )
        if seeds == READOUT_SEEDS
        else (
            ("role_pair", "physical_pair"),
            ("role_pair", "role_group"),
            ("role_gate", "role_pair"),
            ("role_group", "role_scatter"),
            ("physical_group", "physical_scatter"),
            ("role_pair", "gru_pair"),
        )
    )
    for a, b in pairs:
        comparisons[a + "-" + b] = {
            k: interval(
                x["curves"][-1]["sealed"][k] - y["curves"][-1]["sealed"][k]
                for x, y in ((g["arms"][a], g["arms"][b]) for g in grades)
            )
            for k in MEASURES
        }
    return dict(
        seeds=list(seeds),
        arms=arms,
        comparisons=comparisons,
        reproduction=[load("repeat", s) for s in seeds],
        games=sum(row["games"] for a in arms.values() for series in a["games"].values() for row in series),
    )


def summary() -> None:
    boards = set()
    totals = Counter()
    for seed in SEEDS + READOUT_SEEDS:
        for k, layouts in load("layouts", seed).items():
            assert len(layouts) == len(set(layouts)) and boards.isdisjoint(layouts)
            boards.update(layouts)
            totals[k] += len(layouts)
    cohorts = {"address": summarize_cohort(SEEDS), "readout": summarize_cohort(READOUT_SEEDS)}
    run.save(
        run.OUT / "go19_summary.json",
        dict(
            cohorts=cohorts,
            distinct_boards=len(boards),
            boards_by_split=totals,
            games=sum(c["games"] for c in cohorts.values()),
            training_maps=TRAIN,
            qualification_maps=QUALIFY,
            admission_maps=ADMIT,
            formal_maps=SEALED,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("grade", "gameaudit", "repeat", "summary", "all"), default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS + READOUT_SEEDS)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.stage != "summary":
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(worker, [(args.stage, s) for s in args.seeds]))
    if args.stage == "summary" or (args.stage == "all" and set(args.seeds) == set(SEEDS + READOUT_SEEDS)):
        summary()
