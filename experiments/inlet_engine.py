"""Live E23 study. All arms commit before the external GTP verdict is obtained."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np
import torch

from experiments.fjord_engine import (
    DATA, LOG as E22, ROOT, SayuriGTPClient, bisectors, closest, digest, discover_sayuri_paths,
    fit, historical, menu, opening, predict, spatial, target,
)
from experiments.inlet_engine_text import (
    LOCK as TEXT_LOCK, PAIRS, PLAN, OUT as MARGINS,
)
from mqr.studies.inlet_engine import MODES, Student, checked

FROZEN = ROOT / 'analysis/inlet_engine_frozen.md'
LOCK = '6cbc711d6f8a935c5434e1f6334d4419e2280666ed33853a84cfee9890b83647'
TEXT_SHA = '2bb48579f488b6844656c44bb5b734646f99aaccba32aff335f4efc524a2dcd0'
LOG = DATA / 'inlet_engine_games.json'
OUT = DATA / 'inlet_engine.json'
SEEDS = tuple(range(23101, 23133))
STRATA = ('structured', 'independent')
ARMS = {'structured': MODES, 'independent': ('graph', 'table', 'matched', 'full')}
BUDGET = 5
QUESTIONS = 192
RETENTION = 96


def prior() -> tuple:
    """The only offline spatial supervision is the old E21 training coordinates."""
    checked(digest(FROZEN) == LOCK and digest(PLAN) == TEXT_LOCK and digest(MARGINS) == TEXT_SHA,
            'data changed')
    torch.set_num_threads(1)
    info, weights = fit('rich', historical())
    key = sha256(b''.join(v.tobytes() for v in weights)).hexdigest()
    checked(json.loads(E22.read_text())['model']['rich'] == key, 'different spatial proxy')
    return (weights, info['chosen']['temperature']), key


@dataclass(frozen=True)
class Command:
    speaker: int
    phrase: int
    reverse: int
    orientations: tuple


def environment(seed: int) -> list[Command]:
    """Private environment. Public aliases 0..3 and 0..5 do not identify sign bits."""
    r = random.Random(23000000 + seed)
    speaker = [r.randrange(2) for _ in range(4)]
    swap = [r.randrange(2) for _ in range(6)]
    # Grow a bipartite tree without consuming labels or querying future outcomes.
    left, right = [r.randrange(4)], [r.randrange(4)]
    tree = [(left[0], right[0])]
    while len(tree) < 7:
        candidates = [(i, j) for i in range(4) for j in range(4)
                      if (i in left) != (j in right)]
        x, y = r.choice(candidates)
        if x not in left:
            left.append(x)
        if y not in right:
            right.append(y)
        tree.append((x, y))
    remaining = [(i, j) for i in range(4) for j in range(4) if (i, j) not in tree]
    novel = r.sample(remaining, 8)
    lexical = [(r.randrange(4), j) for j in (4, 5)]
    inversion = r.randrange(8)+7
    commands = []
    for phase, (i, j) in enumerate(tree+novel+lexical):
        standard = speaker[i] ^ swap[j] ^ int(phase == inversion)
        iid = standard if phase < 7 else r.randrange(2)
        commands.append(Command(i, j, swap[j], (standard, iid)))
    return commands + [commands[0], commands[7]]


def margin(command: Command, text: dict) -> np.ndarray:
    return np.array([text[PAIRS[command.phrase][j ^ command.reverse]] for j in (0, 1)])


def task(key: int, n: int, model: tuple) -> tuple:
    b, d, r = opening(key, random.Random(7000000 + key).randrange(6))
    pairs = [menu(b, r, 2) for _ in range(n)]
    x, valid = spatial(b, d)
    q = predict(model[0], x, valid, model[1])[2]
    votes = (bisectors(np.array(pairs)) @ q).clip(0., 1.)
    return b, pairs, votes, r.randrange(2)


def classroom(seed: int, model: tuple, judge, replay: list | None = None) -> tuple:
    raw = json.loads(MARGINS.read_text())['margins']
    conditions = [(d, a) for d in STRATA for a in ARMS[d]]
    students = {c: Student(c[1]) for c in conditions}
    paths = {c: [] for c in conditions}
    snapshots = {c: {} for c in conditions}
    log, keys = [], []
    for phase, cmd in enumerate(environment(seed)):
        # Only public names, a reordered pair of cached margins, and the calibration flag.
        starts = {c: s.begin(cmd.speaker, cmd.phrase, margin(cmd, raw), phase < 7)
                  for c, s in students.items()}
        rows = {c: dict(p=[p], paid=[], success=[], actions=[], questions=[], verdicts=[])
                for c, p in starts.items()}
        traces = {c: bytearray() for c in conditions}
        for j in range(BUDGET):
            key = 10000*seed + phase*100 + j
            b, pairs, votes, slot = task(key, 9, model)
            keys.append(sha256(bytes(b.move_history)).hexdigest())
            intentions = {}
            for c, s in students.items():
                forced = intentions[(c[0], 'graph')][1] if c[1] == 'matched' else None
                action, buy, k, response = s.offer(votes, slot, forced)
                intentions[c] = action, buy, k, response
                game = b.copy()
                game.play(pairs[0][action])
                game.play(menu(game, random.Random(900000+key), 1)[0])
                game.play(100)
                game.play(100)
                checked(game.game_over and len(game.move_history) == len(b.move_history)+4,
                        'incomplete short game')
                traces[c].extend([*game.move_history, slot, int(buy), k, response])
            # The teacher can now inspect the original board. Nothing is sent to a
            # learner except the verdict of its paid clarification if it bought one.
            ref = target(judge, b) if replay is None else replay[len(log)]
            checked(b.is_legal(ref) and 0 <= ref < 100, 'invalid prefix target')
            log.append(ref)
            truth = [closest([ref], pair, 0) for pair in pairs]
            for c, s in students.items():
                action, buy, k, response = intentions[c]
                flip = slot ^ cmd.orientations[STRATA.index(c[0])]
                receipt = bool(response == (truth[k] ^ flip)) if buy else None
                s.settle(receipt)
                record = rows[c]
                record['actions'].append(action)
                record['paid'].append(int(buy))
                record['success'].append(int(action == (truth[0] ^ flip)))
                record['questions'].append(k)
                record['verdicts'].append(receipt)
                if buy:
                    record['p'].append(s.p)
        for c, s in students.items():
            edge = s.key
            row = rows[c]
            step = s.finish()
            if not s.revisit:
                snapshots[c][edge] = s.p
            drift = max(abs(s.archive.read(i)-p) for i, p in snapshots[c].items())
            checked(drift < 1.e-12 and len(row['p']) == sum(row['paid'])+1, 'drift or billing')
            if c[1] == 'matched':
                check = rows[(c[0], 'graph')]
                checked(row['paid'] == check['paid'] and row['questions'] == check['questions'],
                        'mismatched receipts')
            row.update(trace=sha256(traces[c]).hexdigest(), step=step, drift=drift)
            paths[c].append(row)
    return dict(refs=log, arms={d: {a: paths[(d, a)] for a in ARMS[d]} for d in STRATA}), keys


def worker(args: tuple) -> tuple:
    rank, model = args
    records, exams = {}, []
    with SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1) as judge:
        for seed in SEEDS[rank::2]:
            records[str(seed)], _ = classroom(seed, model, judge)
            print('student', seed, flush=True)
        for j in range(rank, QUESTIONS+RETENTION, 2):
            key = 233000000+j
            b, _, _, _ = task(key, 8, model)
            exams.append((j, target(judge, b)))
        return records, exams, judge.engine_version


def main() -> None:
    begin = perf_counter()
    model, weights = prior()
    start = perf_counter()
    rows, answers = {}, [None]*(QUESTIONS+RETENTION)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for part, panels, version in pool.map(worker, [(k, model) for k in range(2)]):
            rows.update(part)
            for j, target_id in panels:
                answers[j] = target_id
    checked(len(rows) == len(SEEDS) and None not in answers, 'incomplete')
    result = dict(plan=TEXT_LOCK, frozen=LOCK, margins=TEXT_SHA, proxy=weights,
                  engine=[digest(p) for p in discover_sayuri_paths()], version=version,
                  prior_seconds=start-begin, seconds=perf_counter()-start,
                  students=rows, exams=answers)
    LOG.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
