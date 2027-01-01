"""E30 second cohort. Same moves and labels as passive play unless a certificate is available."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import random
from unittest.mock import patch

from experiments import tidal_cost as trial
from mqr.studies.tidal_cost_isolate import ARMS, Examiner, table

SEEDS, PAPER = range(30701, 30733), 3016000
FILE = trial.OUT/'tidal_cost_isolate.json'
base = trial.prior.study.base


def inputs() -> dict:
    paths = [Path(__file__).resolve(), trial.ROOT/'mqr/studies/tidal_cost_isolate.py',
             trial.ROOT/'analysis/tidal_cost_isolate_plan.md']
    return dict(trial.inputs(), **{
        str(p.relative_to(trial.ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths})


def game(s: Examiner, row, rng: random.Random, trace: list, events: list) -> int:
    b = base.prefix(rng)
    s.open()
    for p in b.move_history:
        s.push(p)
    events.extend(b.move_history)
    extra = random.Random(301620000+sum((i+1)*p for i, p in enumerate(b.move_history)))
    hits = 0
    for _ in range(16):
        pair = tuple(base.menu(b, rng, 2))
        a, buy = s.request(b, pair, extra, base.menu)
        if buy:
            q, answer = s.review
            assert q[0] != q[1] and all(b.is_legal(p) for p in q)
        b.play(pair[a])
        s.push(pair[a])
        white = base.menu(b, rng, 1)[0]
        b.play(white)
        s.push(white)
        y = base.judge(b.move_history[:-2], pair, row.code)
        hits += y == a
        if buy:
            label = base.judge(b.move_history[:-2], q, row.code)
            s.settle(label == answer)
            trace.append(s.guess.best)
            events.extend((*q, answer, label))
        else:
            s.settle(None)
        events.extend((*pair, a, int(buy), white, y))
    b.play(100)
    b.play(100)
    assert b.game_over
    return hits


def run(job: tuple[int, str]) -> tuple:
    seed, arm = job
    worlds = None
    if arm == 'reset':
        worlds = {p: j//91 for j, (t, _, _) in enumerate(trial.schedule(seed)[0]) for p in (t.u, t.v)}
    pupil = Examiner(arm, worlds)
    with patch.object(trial, 'Pupil', lambda name: pupil), patch.object(trial.prior.study, 'game', game):
        _, _, out = trial.run(job)
    out['asked'] = pupil.log
    out['archive'] = [[len(w), m.path, m.drift] for w, _, m in pupil.archive.values()]
    return seed, arm, out


if __name__ == '__main__':
    table()
    trial.collect(FILE, SEEDS, PAPER, ARMS, run, inputs)
