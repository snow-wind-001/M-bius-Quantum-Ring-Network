"""Paired 10×10 matches with a rolling public history and paid online feedback."""

from __future__ import annotations

import copy

from analysis.go17_verify import audit_games, game_record
from mqr.go import GoBoard
from mqr.studies.go17_arena import options, play_series
from mqr.studies.go17_online import Learner
from mqr.studies.go18_growth import bank_id, check_floors
from mqr.studies.go19_roles import live_view
from mqr.studies.go21_stream import TRAIN, answer, inspect_history, trainable, truth


def _summary(series: dict, *, live: bool) -> dict:
    counts = game_record(series)
    counts["updates"] = counts.pop("attempts")
    counts["changed"] = counts.pop("post_changed")
    counts["eligible"] = counts.pop("post_eligible")
    # A rolling game window can enter a held-out combination on a teaching board.
    sealed_hits = sealed_count = 0
    for game in series["games"]:
        paid = 0
        for ply, _, pick, _, used, label in game["decisions"]:
            if label is None:
                assert not used
                continue
            mapping, facts = inspect_history(live_view(game["moves"][:ply]))
            _, q, z, order, _, _ = facts
            held = q ^ z ^ order
            sealed_count += held
            sealed_hits += held * int(pick == label)
            assert used == (live and paid < 4 and mapping in TRAIN and not held)
            paid += int(used)
    counts["sealed_semantic_hits"] = sealed_hits
    counts["sealed_semantic_count"] = sealed_count
    return counts


def arena(learner: Learner, starts: list[list[int]], *, live: bool) -> dict:
    """Play each opening as both colours. Only the live copy can buy feedback."""
    student = copy.deepcopy(learner)
    series = play_series(
        student,
        starts,
        live,
        {},
        feedback_filter=trainable,
        history_view=live_view,
        feedback_rule=answer,
    )
    if bank_id(learner) != bank_id(student):
        raise RuntimeError("Arena updates changed the saved protection examples or floors")
    return dict(
        **_summary(series, live=live),
        live=live,
        initial_version=learner.version,
        final_version=student.version,
        final_floors=check_floors(student),
        series=series,
    )


def verify_arena(starts: list[list[int]], record: dict, *, live: bool) -> dict:
    """Replay legal moves, independent labels, scores and feedback timing from the trace."""
    series = record["series"]
    version = record["initial_version"]
    assert record["live"] is live
    assert record["final_floors"]["violations"] == 0
    audit_games(series, starts, version, history_answer=lambda moves: truth(live_view(moves)))
    for step in series["updates"]:
        assert step["feedback"] == 16 and step["pre_version"] == version
        assert step["min_old_slack"] is None or step["min_old_slack"] >= -1.000001e-5
        version += int(step["accepted"])
        assert step["version"] == version
    assert record["final_version"] == version

    for game in series["games"]:
        opening = starts[game["opening"]]
        assert game["opponent"] == game["opening"] % 2
        assert game["at_pass_limit"] == (len(game["moves"]) > 200)
        board = GoBoard(10, komi=5.5)
        student_plies = []
        for ply, move in enumerate(game["moves"]):
            if ply >= len(opening):
                if board.to_play == game["color"]:
                    student_plies.append(ply)
                else:
                    candidates, values = options(board, game["opponent"])
                    assert move == candidates[int(values[1] > values[0])]
            board.play(move)
        assert [d[0] for d in game["decisions"]] == student_plies

        eligible = hits = post_turns = 0
        first_version = game["decisions"][0][1]
        for _, current, pick, _, _, label in game["decisions"]:
            assert pick in (0, 1)
            if current != first_version:
                post_turns += 1
                eligible += int(label is not None)
                hits += int(pick == label)
        assert (game["post_turns"], game["post_eligible"], game["post_hits"]) == (
            post_turns, eligible, hits
        )
        # A changed binary decision exchanges a hit and a miss in one direction.
        old_hits, changed = game["post_old_hits"], game["post_changed"]
        assert abs(hits - old_hits) <= changed <= min(hits + old_hits, 2 * eligible - hits - old_hits)
        assert (changed - hits + old_hits) % 2 == 0

    summary = _summary(series, live=live)
    assert all(record[k] == value for k, value in summary.items())
    assert summary["feedback"] == 16 * summary["updates"] + summary["pending"]
    assert summary["decisions"] == sum(len(g["decisions"]) for g in series["games"])
    return summary
