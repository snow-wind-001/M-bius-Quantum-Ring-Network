"""Learn public meanings and private conventions from one-bit Go verdicts in the same stream."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
from time import perf_counter

from experiments.arc_encode import features, META
from experiments.tidal_study import prefix, pair, menu, closest
from mqr.studies.arc_protocol import (
    ACTION, BITS, LINEAR, PROGRAM, Lesson, Network, Reader, compose, execute, inverse,
)
from mqr.studies.arc_words import EXAM, OLD, BLANK
from mqr.studies.tidal_words import ROOT, OUT, TRAIN, apply_op
from mqr.studies.tidal_arrivals import PACK

SEEDS = tuple(range(31101, 31149))
ARMS = ('path', 'local', 'trust', 'static', 'direct', 'fresh')
WORLDS = (0, 6, 45)
PATH = OUT / 'arc_study.json'
WORDS = OLD + BLANK
EVAL = [WORDS.index(t) for group in EXAM for t in group]
LABEL = {WORDS.index(t): i for p in (TRAIN, PACK, EXAM) for i, group in enumerate(p) for t in group}
BANK = None


def inputs() -> dict:
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), ROOT/'mqr/studies/arc_protocol.py', META, ROOT/'experiments/tidal_study.py',
        ROOT/'experiments/shore_go.py', ROOT/'experiments/keel_play.py', ROOT/'mqr/go.py')}


def schedule(seed: int, count: int) -> tuple:
    """Teacher-only. Each task has an independent translation, even when the graph connects."""
    r = random.Random(seed)
    anchors = [WORDS.index(t) for group in TRAIN for t in r.sample(group, 2)]
    r.shuffle(anchors)
    pool = sorted(set(LABEL) - set(EVAL) - set(anchors))
    words = r.sample(pool, 45)
    roles = [r.choice(LINEAR) for _ in range(10)]
    edges = list(combinations(range(10), 2))
    r.shuffle(edges)
    corrupt = set(r.sample(range(45), 45)[:count])
    curriculum = []
    for j, (a, b) in enumerate(edges):
        true = compose(roles[b], inverse(roles[a]))
        other = r.choice(LINEAR)
        linear = other if j in corrupt else true
        task = LINEAR.index(linear)*4+r.randrange(4)
        curriculum.append((a, b, task, words[j], j in corrupt, true != linear))
    return anchors, curriculum


def prepare(reader: Reader, keys: list, state: str, p: int, c: int) -> int:
    return execute(p, reader.resolve(keys), c, state)


def answer(p: int, query: list, color: int) -> int:
    for k in query:
        color = apply_op(color, ACTION[PROGRAM[p][BITS[LABEL[k]]]])
    return color


class Game:
    """The referee never discloses an unpaid label. Logs are for offline scoring only."""

    def __init__(self, seed: int):
        self.r = random.Random(seed)
        self.rejected = 0
        while True:
            self.b = prefix(self.r)
            try:
                self.offer = pair(self.b, self.r)
                break
            except ArithmeticError:
                self.rejected += 1
        self.events = []

    def step(self, target: int, pred: int, ask: bool, question: int = -1,
             learner: Lesson | None = None) -> int | None:
        options, votes, _ = self.offer
        a = votes[pred] if learner is None else learner.commit(question, votes)
        assert a == votes[pred]
        before = self.b.move_history.copy()
        self.b.play(options[a])
        for _ in range(256):
            reply = menu(self.b, self.r, 1)[0]
            candidate = self.b.copy()
            candidate.play(reply)
            if len(self.events) < 15:
                try:
                    self.offer = pair(candidate, self.r)
                except ArithmeticError:
                    self.rejected += 1
                    continue
            self.b = candidate
            break
        else:
            raise ArithmeticError('No usable reply')
        hit = closest(before, options, target) == a
        self.events.append([*options, a, reply, question, int(hit), int(ask)])
        if ask:
            if learner is not None:
                learner.grade(hit)
            return pred ^ int(not hit)
        return None

    def finish(self) -> dict:
        self.b.play(100)
        self.b.play(100)
        assert self.b.game_over and len(self.events) == 16
        return dict(prefix=self.b.move_history[:32], moves=self.events, rejected=self.rejected)


def public(game: Game, reader: Reader, k: int, mode: str) -> int:
    code = 0
    for c in range(2):
        pred = prepare(reader, [k], mode, 0, c)
        y = game.step(apply_op(c, LABEL[k]), pred, True)
        code += y << c
    return ACTION[code]


def challenges(seed: int, n: int) -> list:
    r = random.Random(seed)
    return [(r.randrange(2), r.choices(EVAL, k=(1, 1, 2, 4, 8, 16)[j%6])) for j in range(n)]


def blind(game: Game, seed: int, reader: Reader, p: int, goal: int, state: str, n: int) -> int:
    cut = 0
    for c, seq in challenges(seed, n):
        y = answer(goal, seq, c)
        pred = prepare(reader, seq, state, p, c)
        cut += int(prepare(reader, seq, 'cut', p, c) == y)
        game.step(y, pred, False)
    return cut


def run(bank: tuple, seed: int, count: int, arm: str, builder=Lesson) -> dict:
    anchors, tasks = schedule(seed, count)
    tick = perf_counter()
    graph = Network(arm == 'direct')
    mode = 'direct' if arm == 'direct' else 'ring'
    game = Game(seed*100)
    reader = Reader(bank)
    base = {k: public(game, reader, k, mode) for k in anchors}
    reps = {BITS[label]: k for k, label in base.items()}
    assert len(reps) == 4
    start = perf_counter()
    init = reader.learn(base)
    fit = perf_counter()-start
    first = game.finish()
    memory, rows, saved = base.copy(), [], []
    for j, (a, b, target, new, _, _) in enumerate(tasks):
        sid = seed*100+j+1
        game = Game(sid)
        if arm == 'fresh':
            reader = Reader(bank)
            reader.learn(base)
        hint, votes = (None, 0) if arm in ('fresh', 'local') else graph.transport(a, b)
        lesson = builder(hint, arm != 'trust')
        timeline = [lesson.best]
        for t in range(8):
            q = lesson.next_question()
            chosen = q if q >= 0 else t
            c = chosen % 2
            keys = [reps[chosen//2]]
            pred = prepare(reader, keys, mode, lesson.best, c)
            game.step(answer(target, keys, c), pred, q >= 0, q, lesson if q >= 0 else None)
            if q >= 0:
                timeline.append(lesson.best)
        assert lesson.next_question() == -1
        accepted = graph.publish(a, b, lesson) if arm not in ('local', 'fresh') else False
        op = public(game, reader, new, mode)
        memory[new] = op
        start = perf_counter()
        change = reader.learn({new: op}) if arm != 'static' else 0.
        fit += perf_counter()-start
        cut = blind(game, sid, reader, lesson.best, target, mode, 6)
        info = dict(game=game.finish(), hint=hint, votes=votes, certified=accepted, path=timeline,
                    step=change, cut=cut, new=op)
        saved.append(lesson.best)
        if j%9 == 8:
            old = random.Random(sid).randrange(j)
            gid = seed*100+51+j
            visit = Game(gid)
            k = (0 if arm == 'static' else old+1)
            ids = anchors + [q[3] for q in tasks[:k]]
            if arm == 'fresh':
                ids = anchors + ids[-1:]
            previous = Reader(bank)
            previous.learn({key: memory[key] for key in ids})
            blind(visit, gid, previous, saved[old], tasks[old][2], mode, 16)
            info.update(visit=visit.finish(), old=old)
        rows.append(info)
    return dict(seed=seed, first=first, initial=init, tasks=rows, timing=[perf_counter()-tick, fit])


def batch(seed: int) -> dict:
    out = {}
    for count in WORLDS:
        arms = {a: run(BANK, seed, count, a) for a in ARMS}
        for k in ('first', 'tasks', 'initial'):
            assert arms['direct'][k] == arms['path'][k]
        out[str(count)] = arms
    return out


def main() -> None:
    global BANK
    BANK = features()
    t = perf_counter()
    runs = []
    with ProcessPoolExecutor(max_workers=3, initializer=init_worker, initargs=(BANK,)) as jobs:
        for i, row in enumerate(jobs.map(batch, SEEDS)):
            runs.append(row)
            if i%4 == 3:
                print(i+1, round(perf_counter()-t, 2))
    meta = dict(inputs=inputs(), runs=runs)
    if PATH.exists():
        prev = json.loads(PATH.read_bytes())
        for data in (meta, prev):
            for row in data['runs']:
                for world in row.values():
                    for study in world.values():
                        study.pop('timing')
        assert prev == meta
    else:
        PATH.write_text(json.dumps(meta, separators=(',', ':'), allow_nan=False)+'\n')


def init_worker(bank: tuple) -> None:
    global BANK
    BANK = bank


if __name__ == '__main__':
    main()
