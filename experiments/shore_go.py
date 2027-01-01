"""E19. Online state growth on 10x10 Go. Each query comes after the full prefix."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np

from experiments.keel_play import closest, menu
from mqr.go import GoBoard
from mqr.studies.shore_go import Expanding, MODES, State


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "analysis/shore_go_plan.md"
OUT = ROOT / "analysis/results/shore_go.json"
SEEDS = tuple(range(19301, 19333))
PHASES = (("A", 40), ("N", 40), ("A", 8), ("B", 40), ("A", 8),
          ("B", 8), ("C", 40), ("A", 8), ("C", 8), ("ABC", 6))
FIRST = {"A": 0, "B": 3, "C": 6}
BANDS = {"A": (0, 8), "B": (8, 16), "C": (16, 32)}
PAIRS = 16


@dataclass(frozen=True)
class Teacher:
    """Evaluator-private cue. Only the opaque key is sent to a student."""
    key: str
    group: str
    lag: int
    sign: int

    def label(self, history: list[int], pair: tuple[int, int]) -> int:
        if self.group == "N":
            raise ValueError("unlearnable control has no fixed target")
        return closest(history, pair, self.lag) ^ self.sign


def tasks(seed: int) -> dict[str, list[Teacher]]:
    rng = random.Random(1930000 + seed)
    keys = rng.sample(range(13), 13)
    result = {}
    for group, (lo, hi) in BANDS.items():
        result[group] = [Teacher(f"word{keys.pop()}", group, index, rng.randrange(2))
                         for index in rng.sample(range(lo, hi), 4)]
    result["N"] = [Teacher(f"word{keys.pop()}", "N", -1, -1)]
    return result


def prefix(rng: random.Random) -> GoBoard:
    """Draw a common legal 32-move opening independently of any query or learner."""
    board = GoBoard(10)
    for _ in range(32):
        board.play(menu(board, rng, 1)[0])
    return board


def intervention(task: Teacher, rng: random.Random) -> tuple[GoBoard, GoBoard, tuple[int, int]]:
    """Swap one pair of same-colour events. No intervention enters training."""
    lo, hi = BANDS[task.group]
    partners = [j for j in range(lo, hi) if j != task.lag and (j - task.lag) % 2 == 0]
    for _ in range(200):
        left = prefix(rng)
        if len(set(left.move_history)) != 32 or left.board.count(0) != 68:
            continue
        i, j = 31 - task.lag, 31 - rng.choice(partners)
        candidate = left.move_history.copy()
        candidate[i], candidate[j] = candidate[j], candidate[i]
        right = GoBoard(10)
        try:
            for point in candidate:
                right.play(point)
        except ValueError:
            continue
        if left.position_key() != right.position_key() or left.legal_moves() != right.legal_moves():
            continue
        for _ in range(60):
            pair = tuple(menu(left, rng, 2))
            if task.label(left.move_history, pair) != task.label(right.move_history, pair):
                if left.move_history[32-lo:] != right.move_history[32-lo:]:
                    raise AssertionError("intervention changed recent suffix")
                return left, right, pair
    raise RuntimeError("failed to construct held-out counterfactual")


def panel(task: Teacher, rng: random.Random) -> list:
    """The evaluator caches all 64 hypothesis bits. A student's own mask limits access."""
    rows = []
    state = State(32)
    for _ in range(PAIRS):
        left, right, pair = intervention(task, rng)
        for board in (left, right):
            state.start()
            for point in board.move_history:
                state.observe(point)
            votes = state.votes(pair)
            y = task.label(board.move_history, pair)
            if (votes >> (2 * task.lag + task.sign)) & 1 != y:
                raise AssertionError("signed-ring and independent teacher disagree")
            rows.append((votes, y))
    return rows


def probe(student: Expanding, key: str, rows: list, *, recall: bool = False) -> tuple[float, float]:
    ok = [student.diagnostic(key, votes, recall=recall) == y for votes, y in rows]
    return sum(ok) / len(ok), sum(a and b for a, b in zip(ok[::2], ok[1::2])) / (len(ok) // 2)


def test_groups(student: Expanding, groups: dict, panels: dict, *, recall: bool) -> dict:
    results = {}
    for group in BANDS:
        answers = [probe(student, t.key, panels[t.key], recall=recall) for t in groups[group]]
        results[group] = np.mean(answers, axis=0).tolist()
    return results


def complete(board: GoBoard, action: int, seed: int) -> tuple[int, float]:
    """Execute the student's move, white response, then two passes."""
    played = board.copy()
    played.play(action)
    white = menu(played, random.Random(seed), 1)[0]
    played.play(white)
    played.play(100)
    played.play(100)
    if not played.game_over or len(played.move_history) != 36:
        raise AssertionError("incomplete game")
    return white, float(played.score()["margin_black"])


def run_student(seed: int, *, learners: dict | None = None, phases: tuple = PHASES) -> dict:
    groups = tasks(seed)
    prng = random.Random(seed + 700001)
    panels = {t.key: panel(t, prng) for g in BANDS for t in groups[g]}
    order = random.Random(seed + 700002)
    boards = random.Random(seed + 700003)
    random_feedback = random.Random(seed + 700004)
    if learners is None:
        learners = {name: Expanding(name) for name in MODES}
    records = {name: [] for name in learners}
    traces = {name: sha256() for name in learners}
    expected_games = 0
    for index, (phase, repeat) in enumerate(phases):
        items = [t for g in phase for t in groups[g]]
        stream = [t for _ in range(repeat) for t in order.sample(items, len(items))]
        expected_games += len(stream)
        initial = phase in FIRST and FIRST[phase] == index
        progress = {name: {t.key: [0, 0, None] for t in items} for name in learners}
        counters = {name: {"hits": 0, "paid": 0, "cold": 0, "cold_hits": 0, "margin": 0.,
                           "resident": 0, "shadow": 0, "seconds": 0.} for name in learners}
        for task in stream:
            common = prefix(boards)
            pair = tuple(menu(common, boards, 2))
            response_seed = boards.getrandbits(64)
            offers = {}
            for name, student in learners.items():
                t0 = time.perf_counter()
                student.start()
                for point in common.move_history:
                    student.observe(point)
                offers[name] = student.offer(task.key, pair)
                row = counters[name]
                row["seconds"] += time.perf_counter() - t0
                row["resident"] += student.state.width
                row["shadow"] += student.state.width - student.deployed
            # No student receives the outcome before finishing its game.
            target = (random_feedback.randrange(2) if phase == "N"
                      else task.label(common.move_history, pair))
            for name, student in learners.items():
                offer = offers[name]
                black = pair[offer.choice]
                white, margin = complete(common, black, response_seed)
                hit = offer.choice == target
                t0 = time.perf_counter()
                student.settle(hit if offer.buy else None)
                row = counters[name]
                row["seconds"] += time.perf_counter() - t0
                row["hits"] += int(hit)
                row["paid"] += int(offer.buy)
                row["cold"] += int(offer.cold)
                row["cold_hits"] += int(offer.cold and hit)
                row["margin"] += margin
                traces[name].update(bytes([*common.move_history, *pair, black, white,
                                           int(hit), int(offer.buy), int(offer.cold)]))
                p = progress[name][task.key]
                p[0] += 1
                p[1] += int(offer.buy)
                if initial and p[0] % 5 == 0 and p[2] is None:
                    if probe(student, task.key, panels[task.key])[1] >= .80:
                        p[2] = p[1]
        for name, student in learners.items():
            row = counters[name]
            row.update({
                "phase": phase, "games": len(stream), "width": student.deployed,
                "owned": student.owned, "allocated": student.state.width,
                "active": test_groups(student, groups, panels, recall=False),
                "recall": test_groups(student, groups, panels, recall=True),
                "n80": [p[2] for p in progress[name].values()] if initial else [],
                "saved": sum(student.ledger[t.key].saved is not None for t in items),
            })
            records[name].append(row)

    results = {}
    lookup = {t.key: t for group in groups.values() for t in group}
    for name, student in learners.items():
        if student.games != expected_games or student.paid != sum(p["paid"] for p in records[name]):
            raise AssertionError("payment or game ledger mismatch")
        if student.cost["resident_slots"] != sum(p["resident"] for p in records[name]):
            raise AssertionError("unaccounted memory")
        mistaken = sum(e.saved is not None and e.saved != 2 * lookup[k].lag + lookup[k].sign
                       for k, e in student.ledger.items() if lookup[k].group != "N")
        noise = student.ledger[groups["N"][0].key]
        results[name] = {
            "stages": records[name], "cost": dict(student.cost), "events": student.events,
            "paid": student.paid, "games": student.games, "trace": traces[name].hexdigest(),
            "wrong_signed_address": mistaken, "noise_sealed": noise.saved is not None,
            "support_bytes": sum(e.width // 4 for e in student.ledger.values()),
            "noise_promotions": sum(e[2] == "promote" and lookup[e[3]].group == "N" for e in student.events),
        }
    for ring, fifo in (("large", "queue"), ("grow", "grow_queue")):
        if fifo not in results:
            continue
        if results[ring]["trace"] != results[fifo]["trace"] or results[ring]["events"] != results[fifo]["events"]:
            raise AssertionError("equivalent queue mismatch")
    return results



def measures(run: dict) -> dict:
    rows = run["stages"]
    cost = run["cost"]
    main = [rows[FIRST[g]]["active"][g] for g in "BC"]
    n80 = [n for g in "BC" for n in rows[FIRST[g]]["n80"]]
    result = {
        "paid": run["paid"], "bc_paid": sum(rows[FIRST[g]]["paid"] for g in "BC"),
        "primary": float(np.mean([s[1] for s in main])),
        "individual": float(np.mean([s[0] for s in main])),
        "bc_online": sum(rows[FIRST[g]]["hits"] for g in "BC") / 320,
        "online": sum(r["hits"] for r in rows) / run["games"],
        "mixed": rows[-1]["hits"] / rows[-1]["games"],
        "resident": cost["resident_slots"] / run["games"],
        "active": cost["active_slots"] / run["games"],
        "shadow": cost["shadow_slots"] / run["games"],
        "shadow_games": cost["shadow_games"], "peak": cost["peak_slots"],
        "cold": cost["cold"], "cold_hits": sum(row["cold_hits"] for row in rows),
        "noise_promotion": run["noise_promotions"], "noise_sealed": int(run["noise_sealed"]),
        "noise_paid": rows[1]["paid"], "wrong": run["wrong_signed_address"],
        "n80_capped": float(np.mean([x if x is not None else 41 for x in n80])),
        "n80_reached": sum(x is not None for x in n80) / len(n80),
        "support_bytes": run["support_bytes"],
        "mean_us": 1.e6 * sum(r["seconds"] for r in rows) / run["games"],
    }
    for state in ("active", "recall"):
        drops = []
        for g, index in FIRST.items():
            initial = rows[index][state][g][1]
            worst = min(r[state][g][1] for r in rows[index:])
            drops.append(initial - worst)
            result[f"end_{g}_{state}"] = rows[-1][state][g][1]
        result[state + "_drop"] = float(np.mean(drops))
    for kind in ("probe", "promote", "discard", "sleep", "wake"):
        result[kind] = sum(e[2] == kind for e in run["events"])
    return result


def summarize(records: list[dict]) -> dict:
    summaries, signals, effects = {}, {}, {}
    for name in MODES:
        deployments = [s[name] for s in records]
        rows = [measures(s) for s in deployments]
        signals[name] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        fields = {k: float(x.mean()) for k, x in signals[name].items()}
        fields["stages"] = []
        for i, (phase, _) in enumerate(PHASES):
            group = [d["stages"][i] for d in deployments]
            stage = {
                "phase": phase, "paid": float(np.mean([r["paid"] for r in group])),
                "online": float(np.mean([r["hits"] / r["games"] for r in group])),
                "deployed": {str(w): sum(s["width"] == w for s in group) for w in (8, 16, 32)},
            }
            for state in ("active", "recall"):
                stage[state] = {g: np.mean([r[state][g] for r in group], axis=0).tolist() for g in BANDS}
            fields["stages"].append(stage)
        summaries[name] = fields
    idx = np.random.default_rng(19399).integers(len(records), size=(10_000, len(records)))
    for name in MODES:
        if name == "grow":
            continue
        by_field = {}
        for k in ("primary", "individual", "paid", "resident", "bc_paid", "bc_online",
                  "mixed", "online", "active_drop", "recall_drop", "n80_capped"):
            delta = signals["grow"][k] - signals[name][k]
            by_field[k] = [float(delta.mean()), *np.quantile(delta[idx].mean(1), [.025, .975]).tolist()]
        effects[name] = by_field
    return {
        "mean": summaries, "grow_minus": effects,
        "primary_pass": bool(effects["small"]["primary"][1] > 0.
                             and effects["large"]["primary"][1] > -.05
                             and effects["large"]["resident"][0] < 0.),
        "paired_probes": len(records) * 12 * PAIRS,
        "training_games": sum(v["games"] for s in records for v in s.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    started = time.perf_counter()
    plan = sha256(PLAN.read_bytes()).hexdigest()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed, run in zip(SEEDS, pool.map(run_student, SEEDS), strict=True):
            records.append(run)
            if seed % 4 == 0:
                print(seed, flush=True)
    report = summarize(records)
    payload = {"plan": plan, "seeds": SEEDS, "summary": report, "streams": records,
               "wall_seconds": time.perf_counter() - started, "workers": args.workers}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n")
    print(report["training_games"], report["primary_pass"])


if __name__ == "__main__":
    main()
