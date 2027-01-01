"""E24 three-way closed loop. Same histories for identifiability, actual actions for acquisition."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from analysis.sail_summary import paired
from experiments.lagoon_loop_three import OUT as SOURCE, GAIN
from mqr.go import GoBoard
from mqr.studies.lagoon_loop import TABLE, load
from mqr.studies.lagoon_loop_game import HISTORIES, PERMS, Student, Ring, center, route, rank_one

OUT = TABLE.with_name('lagoon_loop_go.json')
SEEDS = tuple(range(24131, 24163))


def alternatives(scenes: list[dict]) -> dict[str, np.ndarray]:
    """The inference front ends see messages, native logits and control responses, never answer IDs."""
    keys = load()
    active = np.array([z['active'] for z in scenes])
    direct = np.array([z['direct'] for z in scenes])
    clean = np.array([z['clean'] for z in scenes])
    live = center(active[:, 1:] - active[:, :1])
    direct_centered = center(direct - direct.mean(1, keepdims=True))
    char, cos = [], []
    for z in scenes:
        gram = TfidfVectorizer(analyzer='char', ngram_range=(1, 4)).fit(z['old'])
        char.append((gram.transform(z['new']) @ gram.transform(z['old']).T).toarray())
        cos.append(np.stack([keys[t] for t in z['new']]) @ np.stack([keys[t] for t in z['old']]).T)
    values = dict(
        live=live,
        direct=center(direct),
        same_ref=center(direct - active[:, :1]),
        direct_centered=direct_centered,
        linear=GAIN * direct_centered,
        clean=center(clean),
        clean_centered=center(clean - clean.mean(1, keepdims=True)),
        semantic=np.stack(cos),
        surface=np.stack(char),
        rank_one=rank_one(live),
        cut=live,
        frozen=live,
    )
    return {k: v.reshape(96, 2, 3, 3) for k, v in values.items()}


def enumerate_routes(choice: np.ndarray, target: np.ndarray, cut: bool) -> dict:
    """[96 scenes, 81 histories]. Confusion on scenes 64–95 is held out for posterior evaluation."""
    cases = np.arange(len(choice))[:, None]
    row = HISTORIES[None, :, 3]
    guess = choice.argmax(-1)
    first = guess[cases, 0, row]
    if cut:
        first = np.zeros_like(first)
    pos = target[cases, 0, row]
    h = np.arange(len(HISTORIES))[None]
    last = guess[cases, 1, HISTORIES[h, first]]
    goal = target[cases, 1, HISTORIES[h, pos]]
    ok = last == goal
    hard = np.array([len(set(x[:3])) == 3 for x in HISTORIES])
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (last[64:], goal[64:]), 1)
    return dict(
        first=(first == pos).mean(1).tolist(),
        action=ok.mean(1).tolist(),
        all_distinct=ok[:, hard].mean(1).tolist(),
        confusion=confusion.tolist(),
        first_unique=int((np.apply_along_axis(lambda r: len(set(r)), 1, guess[:, 0]) == 3).sum()),
        exact_rows=(guess == target).mean((1, 2)).tolist(),
    )


def region(action: int) -> int:
    return 0 if action % 10 <= 2 else (1 if action % 10 <= 6 else 2)


def legal(board: GoBoard, tape: list, zone: int | None = None) -> int:
    return next(p for p in tape if (zone is None or region(p) == zone) and board.is_legal(p))


def play(seed: int, mode: str, choice: np.ndarray, target: np.ndarray, confusion: np.ndarray) -> dict:
    rng = np.random.default_rng([seed, 240032])
    items = rng.permutation(64)[:24].tolist()
    judge = PERMS[rng.integers(6)]
    student = Student(learning=mode != 'frozen')

    def test() -> float:
        return float((confusion * (student.decisions()[:, None] == judge)).sum() / confusion.sum())

    episodes = []
    curve = [test()]
    for game in range(4):
        g = GoBoard(10)
        ring = Ring()
        tapes = [rng.permutation(100).tolist() for _ in range(20)]
        for i in range(8):
            point = legal(g, tapes[i])
            g.play(point)
            if i % 2 == 0:
                ring.push(region(point))
        records = []
        for j in range(6):
            t = items[game * 6 + j]
            options = [legal(g, tapes[8 + 2 * j], z) for z in range(3)]
            x = ring.read()
            first, pred = route(choice[t], x, mode == 'cut')
            action = student.propose(pred)
            g.play(options[action])
            ring.push(region(options[action]))
            g.play(legal(g, tapes[9 + 2 * j]))
            # Environment computes its one-bit verdict only after black and white have acted.
            pos = target[t, 0, x[3]]
            correct = int(judge[target[t, 1, x[pos]]])
            success = action == correct
            student.settle(success)
            curve.append(test())
            records.append(
                dict(
                    scene=t,
                    x=x.tolist(),
                    options=options,
                    selected=first,
                    guess=pred,
                    action=action,
                    correct=correct,
                    verdict=success,
                    posterior=student.p.tolist(),
                )
            )
        for _ in range(2):
            g.play(g.pass_action)
        if not g.game_over or len(g.move_history) != 22:
            raise RuntimeError('Game did not finish')
        episodes.append(dict(moves=g.move_history, records=records))
    if student.paid != 24:
        raise RuntimeError('Lost receipt')
    return dict(
        seed=seed,
        private=judge.tolist(),
        episodes=episodes,
        curve=curve,
        hits=sum(z['verdict'] for e in episodes for z in e['records']),
    )


def main() -> None:
    start = perf_counter()
    data = json.loads(SOURCE.read_text())
    scenes = data['scenes']
    target = np.array([s['target'] for s in scenes]).reshape(96, 2, 3)
    arms = alternatives(scenes)
    runs, metrics = {}, {}
    for mode, choices in arms.items():
        neutral = enumerate_routes(choices, target, mode == 'cut')
        games = [play(seed, mode, choices, target, np.asarray(neutral['confusion'])) for seed in SEEDS]
        runs[mode] = dict(exam=neutral, students=games)
        report = metrics[mode] = {
            k: float(np.mean(neutral[k])) for k in ('action', 'first', 'all_distinct', 'exact_rows')
        }
        report['online'] = np.mean([s['hits'] for s in games]) / 24
        report['held'] = np.mean([s['curve'] for s in games], 0).tolist()
        report['live_minus'] = paired(np.subtract(runs['live']['exam']['action'], neutral['action']))
        report['held_delta'] = paired(
            [
                p['curve'][-1] - q['curve'][-1]
                for p, q in zip(runs['live']['students'], games, strict=True)
            ]
        )
        print(
            mode,
            np.round(
                [report[k] for k in ('first', 'action', 'all_distinct', 'online')]
                + [report['held'][-1]]
                + report['live_minus'],
                4,
            ),
        )
    singular = np.linalg.svd(arms['live'].reshape(-1, 3, 3), compute_uv=False)
    result = dict(
        source=sha256(SOURCE.read_bytes()).hexdigest(),
        topics=sha256(TABLE.read_bytes()).hexdigest(),
        singular=singular.tolist(),
        metrics=metrics,
        runs=runs,
        seconds=perf_counter() - start,
    )
    OUT.write_text(json.dumps(result, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
