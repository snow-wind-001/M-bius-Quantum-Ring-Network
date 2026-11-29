"""Complete 10×10 frozen and within-game learning matches with committed decisions."""

from __future__ import annotations

import json
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import torch

from mqr.go import DefensiveGoTeacher, GoBoard, HeuristicGoTeacher
from mqr.studies.go17_history import Batch, HistorySet, STEPS, groups_for, history_label
from mqr.studies.go17_ring import ARMS


TEACHERS = (HeuristicGoTeacher(), DefensiveGoTeacher())
NEIGHBORS = tuple(tuple(GoBoard(10)._neighbors(p)) for p in range(100))


def options(board: GoBoard, style: int) -> tuple[tuple[int, int], tuple[float, float]]:
    """Nominate one legal point per half with a common deterministic local policy."""
    passes = (100, 100), (-1.0, -1.0)
    occupancy = 100 - board.board.count(0)
    if len(board.move_history) >= 200 or (board.consecutive_passes and occupancy >= 65):
        return passes
    ranks = [[], []]
    color = board.to_play
    for p, stone in enumerate(board.board):
        if stone:
            continue
        adjacent = [board.board[n] for n in NEIGHBORS[p]]
        if all(v == color for v in adjacent):
            continue
        r, c = divmod(p, 10)
        priority = 3 * adjacent.count(-color) + 2 * adjacent.count(color) + adjacent.count(0)
        centrality = 9 - abs(r - 4.5) - abs(c - 4.5)
        ranks[p >= 50].append((priority, centrality, -p, p))
    moves, scores = [], []
    for candidates in ranks:
        shortlist = []
        for *_, p in sorted(candidates, reverse=True):
            value = TEACHERS[style].score_move(board, p)
            if value != float("-inf"):
                shortlist.append((value, -p, p))
                if len(shortlist) == 3:
                    break
        value, _, p = max(shortlist, default=(-1.0, -100, 100))
        moves.append(p)
        scores.append(value)
    if occupancy >= 82 and max(scores) < 12:
        return passes
    return tuple(moves), tuple(scores)


def openings(seed: int) -> list[list[int]]:
    source = HistorySet(seed + 901851)
    result = []
    for i in range(10):
        condition = groups_for("ABCD"[i % 4])[i % 2]
        pair = source.sample(1, [condition], "arena")
        result.append(pair.moves[i % 2].tolist())
    return result


def play_series(
    learner, starts: list[list[int]], live: bool, test: dict[str, Batch],
    *, feedback_filter: Callable[[list[int]], bool] | None = None,
    history_view: Callable[[list[int]], list[int]] | None = None,
    feedback_rule: Callable[[list[int]], int | None] = history_label,
) -> dict:
    pending, games, steps, latency = [], [], [], []
    for i, opening in enumerate(starts):
        for color in (1, -1):
            board = GoBoard(10, komi=5.5)
            for move in opening:
                board.play(move)
            decisions = []
            taught, changed, eligible, old_hits, new_hits, post_turns = 0, 0, 0, 0, 0, 0
            preceding_model = None
            while not board.game_over:
                if board.to_play != color:
                    candidates, values = options(board, i % 2)
                    board.play(candidates[int(values[1] > values[0])])
                    continue
                candidates, _ = options(board, 0)
                history = (
                    board.move_history[-STEPS:] if history_view is None else history_view(board.move_history)
                )
                x = torch.tensor([history], dtype=torch.uint8)
                t0 = time.perf_counter_ns()
                with torch.no_grad():
                    logit = float(learner.model(x))
                latency.append((time.perf_counter_ns() - t0) / 1e6)
                pick = int(logit > 0)
                move = candidates[pick]
                if move == 100 and candidates[1 - pick] != 100:
                    move = candidates[1 - pick]
                ply, v = len(board.move_history), learner.version
                board.play(move)
                label = feedback_rule(history)
                informative = label is not None and 100 not in candidates
                feedback = live and informative and taught < 4 and (
                    feedback_filter is None or feedback_filter(history)
                )
                if preceding_model is not None:
                    post_turns += 1
                    if informative:
                        with torch.no_grad():
                            earlier = int(float(preceding_model(x)) > 0)
                        changed += int(earlier != pick)
                        new_hits += int(pick == label)
                        old_hits += int(earlier == label)
                        eligible += 1
                decisions.append([ply, v, pick, move, feedback, label if informative else None])
                if feedback:
                    taught += 1
                    pending.append((history, label, logit))
                    if len(pending) == 16:
                        batch = Batch(
                            torch.tensor([p[0] for p in pending], dtype=torch.uint8),
                            torch.tensor([p[1] for p in pending], dtype=torch.uint8),
                        )
                        old_model = learner.model
                        step = learner.update(batch, torch.tensor([p[2] for p in pending]))
                        steps.append(dict(game=len(games), ply=ply, **step))
                        if step["version"] != v:
                            preceding_model = old_model
                        pending.clear()
            if board.move_history[-2:] != [100, 100]:
                raise AssertionError("Nonterminal game")
            games.append(
                dict(
                    opening=i,
                    color=color,
                    opponent=i % 2,
                    moves=board.move_history,
                    decisions=decisions,
                    win=int(board.winner() == color),
                    margin=color * board.score()["margin_black"],
                    feedback=taught,
                    post_turns=post_turns,
                    post_eligible=eligible,
                    post_changed=changed,
                    post_hits=new_hits,
                    post_old_hits=old_hits,
                    at_pass_limit=len(board.move_history) > 200,
                )
            )
    ordered = sorted(latency)
    with torch.no_grad():
        held = {
            k: float(((learner.model(b.moves) > 0) == b.labels.bool()).float().mean())
            for k, b in test.items()
        }
    return dict(
        games=games,
        updates=steps,
        pending=len(pending),
        final_holdout=held,
        inference_ms=dict(
            median=statistics.median(ordered), p95=ordered[int(0.95 * (len(ordered) - 1))], n=len(ordered)
        ),
    )


def run_arena(seed: int, cache: Path, out: Path) -> None:
    starts = openings(seed)
    test = torch.load(cache / f"data-{seed}.pt", weights_only=False)["test"]
    arms = {}
    for arm in ARMS:
        arms[arm] = {}
        for name in ("frozen", "live"):
            student = torch.load(cache / f"{arm}-{seed}.pt", weights_only=False, map_location="cpu")
            arms[arm][name] = play_series(student, starts, name == "live", test)
    path = out / f"go17_games_{seed}.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(dict(seed=seed, openings=starts, arms=arms), separators=(",", ":"), allow_nan=False) + "\n"
    )
    tmp.replace(path)
