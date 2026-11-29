"""Independently grade sealed Go20 histories, validate online receipts and replay full Go games."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.go17_verify import audit_games, game_record
from analysis.go19_verify import independent_facts
from experiments.go20_online_rings import ARMS, CACHE, OUT, restore, save
from mqr.go import GoBoard
from mqr.go_agent import GoVectorEncoder
from mqr.studies.go18_growth import check_floors
from mqr.studies.go19_learning import measures
from mqr.studies.go19_roles import WIDTH, live_view
from mqr.studies.go20_stream import MONITOR, SEALED, SEEDS, TASKS, TRAIN, task_order


def read_json(path):
    return json.loads(path.read_text())


def truth(row):
    _, bits = independent_facts(row)
    if bits is None:
        return None
    q, z, a, u = bits
    exceptional = row[2] // 10 >= 5 and 5 <= row[-1] // 10 < 10
    return int(bool(a) != bool(z)) ^ int(exceptional)


def verify_inputs(seed: int) -> dict:
    data = restore(CACHE / f"stream-{seed}.pt")
    formal = restore(CACHE / f"formal-{seed}.pt")
    starts = restore(CACHE / f"starts-{seed}.pt")
    receipt = read_json(OUT / f"go20_layouts_{seed}.json")
    hashes = {s for values in receipt.values() for s in values}
    assert len(hashes) == sum(map(len, receipt.values()))
    assert set(TRAIN).isdisjoint(MONITOR) and not (set(TRAIN) | set(MONITOR)) & set(SEALED)
    encoder = GoVectorEncoder(10, 306, projection_mode="identity")
    parts = [
        ("prior", data["prior"], TRAIN),
        ("stream", data["stream"], TRAIN),
        ("qualify", torch.stack(data["qualify"]), MONITOR),
    ]
    parts.extend(("monitor", panel, MONITOR) for phase in data["panels"] for panel in phase.values())
    parts.extend(("formal", a, SEALED) for a in formal.values())
    count = 0
    seen = {key: set() for key in receipt}
    for split, contents, allowed in parts:
        for quartet in contents.reshape(-1, 4, WIDTH).tolist():
            position = None
            for index, row in enumerate(quartet):
                mapping, (q, z, a, u) = independent_facts(row)
                assert mapping in allowed and (a, u) == divmod(index, 2)
                board = GoBoard(10)
                for p in row:
                    board.play(p)
                assert board.board.count(0) == 86
                sig = hashlib.sha256(bytes(p + 1 for p in board.board)).hexdigest()
                current = (
                    board.position_key(),
                    tuple(board.legal_moves()),
                    encoder.exact_features(board).numpy().tobytes(),
                )
                if position is not None:
                    assert current == position
                position = current
                seen[split].add(sig)
            count += 1
    for name in ("prior", "stream", "qualify", "monitor", "formal"):
        assert seen[name] == set(receipt[name]), name
    for row in starts:
        board = GoBoard(10)
        for p in row:
            board.play(p)
        assert hashlib.sha256(bytes(p + 1 for p in board.board)).hexdigest() in receipt["arena"]
    for name, panel in formal.items():
        mappings = Counter()
        for family in panel.tolist():
            for quartet in family:
                for row in quartet:
                    mapping, _ = independent_facts(row)
                    mappings[mapping] += 1
                    assert (int(row[2] >= 50), int(row[-1] >= 50)) == TASKS[name]
            y = [[truth(row) for row in q] for q in family]
            assert y[0] == y[2] and y[1] == y[3] and all(a != b for a, b in zip(y[0], y[1]))
        assert set(mappings) == set(SEALED) and len(set(mappings.values())) == 1
    for name, block in zip(task_order(seed), data["stream"]):
        for family in block.tolist():
            for quartet in family:
                for row in quartet:
                    assert (int(row[2] >= 50), int(row[-1] >= 50)) == TASKS[name]
    return dict(checked_quartets=count, mapped_layouts=len(hashes), openings=len(starts))


def measurements(logits, labels):
    m = measures(logits, labels)
    good = ((logits > 0) == labels.bool()).reshape(-1, 2, 2, 4)
    m["exchange_correct"] = float((good[:, 0] & good[:, 1]).double().mean())
    m["reverse_correct"] = float((good[:, :, 0] & good[:, :, 1]).double().mean())
    return m


@torch.inference_mode()
def grade(seed: int, arm: str) -> dict:
    raw = read_json(OUT / f"go20_train_{arm}_{seed}.json")
    trained = restore(CACHE / f"{arm}-{seed}.pt")
    data = restore(CACHE / f"stream-{seed}.pt")
    formal = restore(CACHE / f"formal-{seed}.pt")
    panels = [formal[name].reshape(-1, WIDTH) for name in TASKS]
    rows = torch.cat(panels)
    labels = torch.tensor([truth(row) for row in rows.tolist()])
    stages, diagnostics = [], {}
    for idx, model in enumerate(trained["stages"]):
        model.eval()
        meter = Counter()
        model.meter = meter
        logits = model(rows)
        model.meter = None

        def parts(scores):
            return {k: measurements(a, y) for k, a, y in zip(TASKS, scores.chunk(4), labels.chunk(4))}

        stages.append(parts(logits))
        if idx % 4 == 0:
            cut = model(rows, cut=True)
            base = model(rows, base_only=True)
            encoded = model.encode(rows)
            no_angles = (
                model.score_encoded(*encoded, angles=torch.zeros_like(model.angle_table()))
                if model.angle_scope != "none"
                else logits
            )
            diagnostics[idx] = dict(
                meter=dict(meter),
                dispatch=model.dispatch.tolist(),
                cut_edge=parts(cut),
                base_only=parts(base),
                zero_angle=parts(no_angles),
                changed={
                    k: int(((v > 0) != (logits > 0)).sum())
                    for k, v in (("cut_edge", cut), ("base_only", base), ("zero_angle", no_angles))
                },
            )
        if idx < 32:
            phase, w = divmod(idx, 4)
            family = data["stream"][phase, w].reshape(-1, WIDTH)
            receipt = raw["phases"][phase]["trace"][w]
            assert (model(family) > 0).int().tolist() == receipt["choices"]
            assert [truth(row) for row in family.tolist()] == receipt["labels"]
    assert len(stages) == 33 and check_floors(trained["final"])["violations"] == 0
    first = {}
    for name in "CD":
        start = task_order(seed).index(name) * 4
        hits = [
            j * 16
            for j in range(5)
            if min(stages[start + j][name][k] for k in ("invariant", "flip")) >= 0.8
        ]
        first[name] = hits[0] if hits else None
    old_at = lambda idx: sum(stages[idx][k]["accuracy"] for k in "AB") / 2
    return dict(
        stages=stages,
        diagnostics=diagnostics,
        first=first,
        old_initial=old_at(0),
        old_final=old_at(32),
        old_min=min(old_at(i) for i in range(33)),
        old_retained=all(
            stages[32][k]["accuracy"] >= max(0.80, stages[0][k]["accuracy"] - 0.05) for k in "AB"
        ),
    )


def games(seed: int, arm: str) -> dict:
    starts = restore(CACHE / f"starts-{seed}.pt")
    version = restore(CACHE / f"{arm}-{seed}.pt")["final"].version
    result = {}
    for mode, series in read_json(OUT / f"go20_games_{arm}_{seed}.json").items():
        audit_games(series, starts, version, history_answer=lambda moves: truth(live_view(moves)))
        assert not series["final_floors"]["violations"]
        for g in series["games"]:
            assert g["feedback"] <= 4
            if mode == "frozen" or independent_facts(g["moves"][:WIDTH])[0] in SEALED:
                assert g["feedback"] == 0
        record = game_record(series)
        record["by_color_opponent"] = {
            f"{c}/{o}": [
                sum(g["win"] for g in series["games"] if g["color"] == c and g["opponent"] == o),
                sum(1 for g in series["games"] if g["color"] == c and g["opponent"] == o),
            ]
            for c in (1, -1)
            for o in (0, 1)
        }
        result[mode] = record
    return result


def worker(job):
    phase, seed, arm = job
    torch.set_num_threads(1)
    if phase == "inputs":
        save(OUT / f"go20_verified_inputs_{seed}.json", verify_inputs(seed))
    else:
        fn = grade if phase == "grade" else games
        save(OUT / f"go20_verified_{phase}_{arm}_{seed}.json", fn(seed, arm))
    print(phase, seed, arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=("inputs", "grade", "games"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--arms", nargs="+", choices=(*ARMS, "reuse_first"), default=ARMS)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    jobs = [
        (args.stage, s, a) for s in args.seeds for a in (("",) if args.stage == "inputs" else args.arms)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(worker, jobs))
