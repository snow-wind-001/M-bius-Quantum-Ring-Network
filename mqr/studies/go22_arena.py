"""Go22 opening recall in paired, complete 10×10 games with delayed feedback."""

from __future__ import annotations

from collections.abc import Callable

from mqr.go import GoBoard
from mqr.studies.go17_arena import options


Answer = Callable[[list[int], int], int]
Update = Callable[[list[tuple[list[int], int, int]]], bool]
WIDTH = 56
WINDOW = 16


def _validate(starts: list[list[int]], teach: list[bool]) -> None:
    if len(starts) != len(teach) or any(len(s) != WIDTH for s in starts):
        raise ValueError("Expected one teaching flag per 56-ply opening")
    if any(type(flag) is not bool for flag in teach):
        raise ValueError("Teaching flags must be Boolean")
    paid = {tuple(s) for s, flag in zip(starts, teach) if flag}
    if any(tuple(s) in paid for s, flag in zip(starts, teach) if not flag):
        raise ValueError("A sealed opening also appears in teaching")


def _summary(games: list[dict], updates: list[dict], teach: list[bool]) -> dict:
    hits = total = feedback = sealed_hits = sealed_total = 0
    for game in games:
        for d in game["decisions"]:
            correct = d["pick"] == d["label"]
            total += 1
            hits += correct
            feedback += d["paid"]
            if not teach[game["opening"]]:
                sealed_total += 1
                sealed_hits += correct
    return dict(
        wins=sum(g["win"] for g in games), plies=sum(len(g["moves"]) for g in games),
        forced=sum(len(g["moves"]) > 200 for g in games), hits=hits, total=total,
        sealed_hits=sealed_hits, sealed_total=sealed_total, feedback=feedback,
        attempts=len(updates), accepted=sum(u["accepted"] for u in updates),
        pending=feedback % WINDOW,
    )


def play(
    starts: list[list[int]], teach: list[bool], predict: Answer, truth: Answer,
    update: Update | None = None,
) -> dict:
    """Query four public keys once each on the first four student turns.

    Both colours see the same opening. A query requires two playable stones.
    The common policy handles later turns and missing choices. Only the update
    callback receives feedback, in 16-row windows spanning games.
    """
    _validate(starts, teach)
    games, updates, pending = [], [], []
    version = 0
    for i, opening in enumerate(starts):
        start = GoBoard(10, komi=5.5)
        for move in opening:
            start.play(move)
        if start.game_over:
            raise ValueError("Opening must not be a finished game")
        for color in (1, -1):
            board, turns, decisions = start.copy(), 0, []
            while not board.game_over:
                student = board.to_play == color
                candidates, scores = options(board, 0 if student else i % 2)
                query = student and turns < 4 and board.pass_action not in candidates
                if student:
                    turns += 1
                if not query:
                    board.play(candidates[int(scores[1] > scores[0])])
                    continue

                key = (len(games) + turns - 1) % 4
                ply = len(board.move_history)
                pick = predict(opening.copy(), key)
                if pick not in (0, 1):
                    raise ValueError("Expected a binary prediction")
                board.play(candidates[int(pick)])
                label = truth(opening.copy(), key)
                if label not in (0, 1):
                    raise ValueError("Expected a binary teacher answer")
                paid = update is not None and teach[i]
                decisions.append(dict(
                    ply=ply, key=key, pick=int(pick), version=version, label=int(label), paid=paid,
                ))
                if paid:
                    pending.append((opening.copy(), key, int(label)))
                    if len(pending) == WINDOW:
                        accepted = bool(update(pending))
                        pending = []
                        updates.append(dict(
                            game=len(games), ply=ply, pre_version=version,
                            accepted=accepted, version=version + accepted,
                        ))
                        version += accepted
            margin = color * board.score()["margin_black"]
            games.append(dict(
                opening=i, color=color, opponent=i % 2, moves=board.move_history,
                decisions=decisions, margin=margin, win=int(margin > 0),
            ))
    return dict(
        games=games, live=update is not None, updates=updates, final_version=version,
        **_summary(games, updates, teach),
    )


def verify(record: dict, starts: list[list[int]], teach: list[bool], truth: Answer) -> dict:
    """Replay the public protocol, legal moves, grades and feedback transactions."""
    _validate(starts, teach)
    assert type(record["live"]) is bool and len(record["games"]) == 2 * len(starts)
    version = paid = attempts = 0
    for j, game in enumerate(record["games"]):
        i, color = j // 2, (1, -1)[j % 2]
        assert (game["opening"], game["color"], game["opponent"]) == (i, color, i % 2)
        moves = game["moves"]
        assert moves[:WIDTH] == starts[i] and WIDTH < len(moves) <= 202
        assert moves[-2:] == [100, 100]
        board = GoBoard(10, komi=5.5)
        count = 0
        for ply, move in enumerate(moves):
            if ply >= WIDTH:
                student = board.to_play == color
                candidates, scores = options(board, 0 if student else i % 2)
                turn = (ply - WIDTH) // 2
                if student and turn < 4 and 100 not in candidates:
                    assert count < len(game["decisions"])
                    d = game["decisions"][count]
                    key = (j + turn) % 4
                    assert (d["ply"], d["key"], d["version"]) == (ply, key, version)
                    assert d["pick"] in (0, 1) and move == candidates[d["pick"]]
                    assert d["label"] == truth(starts[i].copy(), key)
                    assert d["paid"] is (record["live"] and teach[i])
                    count += 1
                    paid += d["paid"]
                    if d["paid"] and paid % WINDOW == 0:
                        assert attempts < len(record["updates"])
                        step = record["updates"][attempts]
                        assert (step["game"], step["ply"], step["pre_version"]) == (j, ply, version)
                        assert type(step["accepted"]) is bool
                        version += step["accepted"]
                        assert step["version"] == version
                        attempts += 1
                else:
                    assert move == candidates[int(scores[1] > scores[0])]
            assert board.is_legal(move)
            board.play(move)
        assert board.game_over and count == len(game["decisions"])
        assert game["margin"] == color * board.score()["margin_black"]
        assert game["win"] == int(board.winner() == color)
    assert attempts == len(record["updates"]) and record["final_version"] == version
    summary = _summary(record["games"], record["updates"], teach)
    assert all(record[k] == value for k, value in summary.items())
    return summary
