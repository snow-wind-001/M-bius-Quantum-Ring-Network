"""Aggregate the audited Go20 outcomes by training seed and generate the Chinese research report."""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.go20_online_rings import ARMS, FOLLOWUP_ARMS, OUT, save
from mqr.studies.go20_stream import FOLLOWUP_SEEDS, SEEDS, task_order

T7 = 2.3646242516
NAMES = {
    "tagged": "带角色编号的单环",
    "single": "角色共享单环",
    "dense": "常开双环",
    "fixed_sparse": "固定稀疏双环",
    "independent": "独立环＋准入",
    "permutation": "置换连接＋准入",
    "pool": "普通预分配池",
    "adaptive": "普通正交增环",
    "gru": "单个局部 GRU",
    "selective_gru": "两个可选择的 GRU",
    "angle_one": "单环＋按环选角",
    "angle_adaptive": "按环选角＋增环",
    "angle_economy": "节省试用的正交增环",
    "angle_economy_pool": "同策略预分配池",
    "angle_table": "单环＋四个上下文角",
    "reuse_first": "先复用再试环",
}


def load(name):
    return json.loads((OUT / (name + ".json")).read_text())


def paired(values):
    assert len(values) == 8
    m = st.mean(values)
    radius = T7 * st.stdev(values) / math.sqrt(len(values))
    return [m, m - radius, m + radius]


def rates(m):
    return {
        k: m[k]
        for k in (
            "accuracy",
            "invariant",
            "flip",
            "all_four",
            "exchange_correct",
            "reverse_correct",
            "loss",
        )
    }


def one_seed(arm, seed):
    t = load(f"go20_train_{arm}_{seed}")
    g = load(f"go20_verified_grade_{arm}_{seed}")
    games = load(f"go20_verified_games_{arm}_{seed}")
    stages = g["stages"]
    rec = t["phases"]
    lineage, tried, shadows = [], [], []
    choices, candidates, skipped = Counter(), Counter(), Counter()
    cut, bypass, no_angles = [], [], []
    peak, all_macs = 0, 0
    for i, p in enumerate(rec):
        choice = p["selected"]
        choices[choice.split("-")[0]] += 1
        candidates.update(v["action"] for v in p["branches"].values())
        skipped.update(v.get("reason", "hard_floor") for v in p["skipped"])
        shadow = [u for v in p["branches"].values() for u in v["updates"]]
        shadows.extend(shadow)
        tried.extend(p["updates"] + shadow)
        lineage.extend(
            p["updates"]
            if choice == "reuse"
            else p["updates"][: p.get("trial_window", 1)] + p["branches"][choice]["updates"]
        )
        assert all(
            u["min_old_slack"] is None or u["min_old_slack"] >= -1.000001e-5 for u in p["updates"] + shadow
        )
        all_macs += p["serving_meter"]["affine_macs"] + sum(
            u["meter"]["affine_macs"] for u in p["updates"] + shadow
        )
        peak = max(peak, p["peak_bytes"])
        if task_order(seed)[i] == "D" and p["dispatch"][1]:
            d = g["diagnostics"][str(4 * (i + 1))]
            full = stages[4 * (i + 1)]["D"]["all_four"]
            cut.append(full - d["cut_edge"]["D"]["all_four"])
            bypass.append(full - d["base_only"]["D"]["all_four"])
            no_angles.append(full - d["zero_angle"]["D"]["all_four"])
    old0 = st.mean(stages[0][k]["all_four"] for k in "AB")
    old_last = st.mean(stages[-1][k]["all_four"] for k in "AB")
    new_first = {name: g["first"][name] for name in "CD"}
    within_paid = {name: (None if n is None else n + 32 * int(n == 64)) for name, n in new_first.items()}
    first_total = {
        name: (None if n is None else 576 + 96 * task_order(seed).index(name) + n)
        for name, n in within_paid.items()
    }
    sustained = all(
        stage[k]["accuracy"] >= max(0.80, stages[0][k]["accuracy"] - 0.05) for stage in stages for k in "AB"
    )
    qualified = all(t["initial"]["qualified"])
    result = dict(
        seed=seed,
        qualified=qualified,
        old_quartet_start=old0,
        old_quartet_final=old_last,
        old_initial=g["old_initial"],
        old_final=g["old_final"],
        old_min=g["old_min"],
        old_retained=g["old_retained"],
        joint=g["old_retained"] and all(v is not None for v in new_first.values()),
        sustained=sustained,
        first=new_first,
        first_paid_in_phase=within_paid,
        first_paid_since_start=first_total,
        D_first_curve=[stages[4 * task_order(seed).index("D") + j]["D"]["all_four"] for j in range(5)],
        initial={k: rates(v) for k, v in stages[0].items()},
        final={k: rates(v) for k, v in stages[-1].items()},
        choices=dict(choices),
        trials=dict(candidates),
        skipped=dict(skipped),
        final_issued=rec[-1]["issued"],
        final_dispatch=rec[-1]["dispatch"],
        attempts=len(lineage),
        accepted=sum(u["accepted"] for u in lineage),
        step_sum=sum(u["step_norm"] for u in lineage),
        rotation_sum=sum(abs(u["rotation_radians"]) for u in lineage),
        active_steps=sum(u["active_constraints"] > 0 for u in lineage),
        shadow_attempts=len(shadows),
        shadow_accepts=sum(u["accepted"] for u in shadows),
        replay=sum(u["replay_reads"] for u in tried),
        peak_normals=max(u["normal_bytes"] for u in tried),
        peak_bytes=peak,
        affine_macs=all_macs,
        prior_macs=t["initial"]["affine_macs"],
        train_seconds=sum(p["seconds"] for p in rec),
        final_resources=t["final"],
        initial_alloc=rec[0]["resources"]["allocated_params"],
        prior_alloc=t["initial"]["resource"]["allocated_params"],
        feedback=dict(prior=512, qualification=64, new=512, monitor=256),
        shadow_label_uses=16 * len(shadows),
        cut_D=st.mean(cut) if cut else None,
        bypass_D=st.mean(bypass) if bypass else None,
        remove_angles_D=st.mean(no_angles) if no_angles else None,
        games=games,
        returns=[
            dict(
                task=task_order(seed)[i],
                prior=stages[4 * i][task_order(seed)[i]]["all_four"],
                after=stages[4 * (i + 1)][task_order(seed)[i]]["all_four"],
                decision=rec[i]["selected"],
            )
            for i in range(8)
        ],
        final_meter=g["diagnostics"]["32"]["meter"],
    )
    return result


def summarize(rows):
    mean = lambda key: st.mean(x[key] for x in rows)
    sums = lambda k: sum((Counter(x[k]) for x in rows), Counter())
    game_summary = {}
    for mode in rows[0]["games"]:
        games = [x["games"][mode] for x in rows]
        item = {
            k: sum(g[k] for g in games)
            for k in (
                "games",
                "wins",
                "feedback",
                "attempts",
                "accepted",
                "plies",
                "answer_count",
                "answer_hits",
                "pending",
                "post_changed",
                "post_eligible",
            )
        }
        item["mean_seed_p95_ms"] = st.mean(g["p95_ms"] for g in games)
        item["colors_opponents"] = {
            key: [sum(g["by_color_opponent"][key][j] for g in games) for j in (0, 1)]
            for key in games[0]["by_color_opponent"]
        }
        game_summary[mode] = item
    first = {}
    for name in "CD":
        vals = [x["first"][name] for x in rows]
        first[name] = dict(
            per_seed=vals,
            reached=sum(v is not None for v in vals),
            restricted_mean=st.mean(64 if v is None else v for v in vals),
            paid_restricted_mean=st.mean(
                96 if x["first_paid_in_phase"][name] is None else x["first_paid_in_phase"][name]
                for x in rows
            ),
            paid_since_start=[x["first_paid_since_start"][name] for x in rows],
        )
    return dict(
        first=first,
        qualified=sum(x["qualified"] for x in rows),
        old_retained=sum(x["old_retained"] for x in rows),
        joint=sum(x["joint"] for x in rows),
        sustained=sum(x["sustained"] for x in rows),
        sustained_joint=sum(x["sustained"] and x["joint"] for x in rows),
        old_initial=mean("old_initial"),
        old_final=mean("old_final"),
        old_min=mean("old_min"),
        old_quartet_start=mean("old_quartet_start"),
        old_quartet_final=mean("old_quartet_final"),
        final={
            task: {k: st.mean(x["final"][task][k] for x in rows) for k in rows[0]["final"][task]}
            for task in "ABCD"
        },
        choices=dict(sums("choices")),
        trials=dict(sums("trials")),
        skipped=dict(sums("skipped")),
        resources={
            k: mean(k)
            for k in (
                "attempts",
                "accepted",
                "step_sum",
                "rotation_sum",
                "active_steps",
                "shadow_attempts",
                "shadow_accepts",
                "replay",
                "peak_normals",
                "peak_bytes",
                "affine_macs",
                "prior_macs",
                "train_seconds",
                "shadow_label_uses",
                "initial_alloc",
                "prior_alloc",
                "final_issued",
            )
        },
        final_resources={
            k: st.mean(x["final_resources"][k] for x in rows) for k in rows[0]["final_resources"]
        },
        ablation_D={
            k: paired([100 * x[k] for x in rows]) if all(x[k] is not None for x in rows) else None
            for k in ("cut_D", "bypass_D", "remove_angles_D")
        },
        games=game_summary,
        inference_macs=st.mean(
            x["final_meter"]["affine_macs"] / x["final_meter"]["histories"] for x in rows
        ),
        extra_executed=st.mean(
            x["final_meter"].get("extra_histories", 0) / x["final_meter"]["histories"] for x in rows
        ),
    )


def branch_results(arm):
    by_choice = {}
    for seed in SEEDS:
        record = load(f"go20_branches_{arm}_{seed}")
        assert record["identical_snapshots"] == 32
        for p in record["phases"]:
            chosen, task = p["selected"], p["task"]
            if chosen == "reuse":
                continue
            bucket = by_choice.setdefault(chosen.split("-")[0], [])
            m = p["alternatives"][task]
            bucket.append(
                dict(
                    seed=seed,
                    task=task,
                    chosen=chosen,
                    delta_formal_quartet=m[chosen]["all_four"] - m["reuse"]["all_four"],
                    delta_hits=m[chosen]["hits"] - m["reuse"]["hits"],
                    candidate_quartets={k: v["all_four"] for k, v in m.items()},
                    candidate_losses={k: v["loss"] for k, v in m.items()},
                )
            )
    return by_choice


def main():
    rows = {a: [one_seed(a, s) for s in SEEDS] for a in ARMS}
    stats = {a: summarize(v) for a, v in rows.items()}
    contrasts = {}
    for a, b in (
        ("single", "tagged"),
        ("adaptive", "single"),
        ("angle_adaptive", "angle_one"),
        ("angle_economy", "angle_one"),
        ("angle_economy", "angle_adaptive"),
        ("angle_economy", "angle_table"),
        ("angle_economy", "angle_economy_pool"),
        ("angle_economy", "selective_gru"),
        ("angle_table", "single"),
    ):
        pairs = list(zip(rows[a], rows[b]))
        choices = lambda r: 64 if r["first"]["D"] is None else r["first"]["D"]
        contrasts[a + "/" + b] = dict(
            initial_old_quartet_pp=paired(
                [100 * (x["old_quartet_start"] - y["old_quartet_start"]) for x, y in pairs]
            ),
            D_final_quartet_pp=paired(
                [100 * (x["final"]["D"]["all_four"] - y["final"]["D"]["all_four"]) for x, y in pairs]
            ),
            D_first_restricted=paired([choices(x) - choices(y) for x, y in pairs]),
            old_final_pp=paired([100 * (x["old_final"] - y["old_final"]) for x, y in pairs]),
            train_mmac=paired([(x["affine_macs"] - y["affine_macs"]) / 1e6 for x, y in pairs]),
            live_win_pp=paired(
                [100 * (x["games"]["live"]["wins"] - y["games"]["live"]["wins"]) / 16 for x, y in pairs]
            ),
        )
    sig = [h for s in SEEDS for values in load(f"go20_layouts_{s}").values() for h in values]
    assert len(sig) == len(set(sig))
    assert all(stats[a]["games"]["live"]["games"] == 128 for a in ARMS)
    result = dict(
        seeds=list(SEEDS),
        per_seed=rows,
        arms=stats,
        contrasts=contrasts,
        branches={a: branch_results(a) for a in ("angle_adaptive", "angle_economy")},
        audited=dict(
            layouts=len(sig),
            quartets=sum(load(f"go20_verified_inputs_{s}")["checked_quartets"] for s in SEEDS),
            games=sum(m["games"] for r in stats.values() for m in r["games"].values()),
            snapshot_replays=2 * len(SEEDS) * 32,
        ),
    )
    fresh = {a: [one_seed(a, s) for s in FOLLOWUP_SEEDS] for a in FOLLOWUP_ARMS}
    fresh_stats = {a: summarize(r) for a, r in fresh.items()}
    fresh_signatures = [
        h for s in FOLLOWUP_SEEDS for values in load(f"go20_layouts_{s}").values() for h in values
    ]
    assert len(set(sig + fresh_signatures)) == len(sig) + len(fresh_signatures)
    result["followup"] = dict(
        seeds=list(FOLLOWUP_SEEDS),
        per_seed=fresh,
        arms=fresh_stats,
        contrasts={
            b: {
                "paid_D_restricted": paired(
                    [
                        (96 if x["first_paid_in_phase"]["D"] is None else x["first_paid_in_phase"]["D"])
                        - (96 if y["first_paid_in_phase"]["D"] is None else y["first_paid_in_phase"]["D"])
                        for x, y in zip(fresh["reuse_first"], fresh[b])
                    ]
                ),
                "D_final_quartet_pp": paired(
                    [
                        100 * (x["final"]["D"]["all_four"] - y["final"]["D"]["all_four"])
                        for x, y in zip(fresh["reuse_first"], fresh[b])
                    ]
                ),
                "old_final_pp": paired(
                    [
                        100 * (x["old_final"] - y["old_final"])
                        for x, y in zip(fresh["reuse_first"], fresh[b])
                    ]
                ),
                "train_mmac": paired(
                    [
                        (x["affine_macs"] - y["affine_macs"]) / 1e6
                        for x, y in zip(fresh["reuse_first"], fresh[b])
                    ]
                ),
                "live_win_pp": paired(
                    [
                        100 * (x["games"]["live"]["wins"] - y["games"]["live"]["wins"]) / 16
                        for x, y in zip(fresh["reuse_first"], fresh[b])
                    ]
                ),
            }
            for b in ("angle_economy", "angle_table")
        },
        audited=dict(
            layouts=len(fresh_signatures),
            snapshot_replays=sum(
                load(f"go20_branches_reuse_first_{s}")["identical_snapshots"] for s in FOLLOWUP_SEEDS
            ),
            quartets=sum(load(f"go20_verified_inputs_{s}")["checked_quartets"] for s in FOLLOWUP_SEEDS),
            games=sum(m["games"] for a in fresh_stats.values() for m in a["games"].values()),
        ),
    )
    save(OUT.parent / "go20_summary.json", result)


if __name__ == "__main__":
    main()
