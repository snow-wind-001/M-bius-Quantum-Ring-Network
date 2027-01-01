"""E18 exact prefix forks on common hidden requests. Program teacher, actual board play."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import random

import numpy as np

from experiments.sound_play import (
    ROOT, SEEDS, SHIFTS, Exam, GoBoard, Navigator, Trial, course, language, menu,
    OUT as MAIN,
)

PLAN = ROOT/'analysis/sound_probe_plan.md'
LOCK = 'f65f56ccb64758b4c3885523870d5da2e0dcc3c490aa6b19dacaa005a25e6567'
OUT = ROOT/'analysis/results/sound_probe.json'
HISTORY = (0, 2, 4, 6, 8)
NEW = ('jade', 'kite', 'linen', 'maple')
ARMS = ('shared', 'literal', 'shared64', 'literal64')


def check(ok: bool, why: str) -> None:
    if not ok:
        raise ArithmeticError(why)


def make_tasks(seed: int, domain: str) -> tuple:
    """Old test keys and unseen operators. Only the evaluator keeps hidden addresses."""
    stages, _, test = course(seed, domain)
    seen = {t.key[1:] for block in stages[:8] for t in block}
    check(not seen & {t.key[1:] for t in test}, 'held address/operator')
    original = {t.key[1]: t.lag for t in stages[0]}
    rng = random.Random(seed+18810000)
    increments = rng.sample(range(8), 4)
    new = []
    for t in test:
        phrase, root, op = t.key
        k = SHIFTS.index(op)-4
        lag = (original[root]+increments[k])%8 if domain == 'cyclic' else rng.randrange(8)
        new.append(Trial((phrase, root, NEW[k]), lag, t.sign))
    r = random.Random(seed+18823000)
    order = [i for _ in range(16) for i in r.sample(range(8), 8)]
    noise = [r.random() < .06 for _ in order]
    return dict(held=test, novel=new), order, noise


def score(p: Navigator, tasks: list, exam: Exam) -> list:
    return [exam.rate(p, t) for t in tasks]


def stage(p: Navigator, tasks: list, order: list, noise: list, board_seed: int,
          initial: int, exam: Exam, cap: int = 128) -> dict:
    """One live 128-action branch. Initial controls board RNG only, never a policy input."""
    before = p.paid
    hits, buys, games = [], [], []
    wrong = declines = 0
    history = [score(p, tasks, exam)]
    paid = [0]
    trace = bytearray()
    for i, j in enumerate(order):
        n = initial+i
        if i%32 == 0:
            board = GoBoard(10)
            p.clear_board()
            for k in range(8):
                a = menu(board, random.Random(board_seed*1000000+n*200+k), 1)[0]
                board.play(a)
                p.observe(a)
            captures = 0
        offset = board_seed*1000000+n*200+60
        pair = tuple(menu(board, random.Random(offset), 2))
        task = tasks[j]
        o = p.offer(*task.key, pair)
        ask = o.buy and p.paid-before < cap
        ok = o.choice == task.action(board.move_history, pair)
        black = pair[o.choice]
        captures += board.play(black).captures
        white = menu(board, random.Random(offset+1), 1)[0]
        captures += board.play(white).captures
        p.observe(black)
        p.observe(white)
        if o.buy and not ask:
            p.decline()
            declines += 1
        else:
            p.settle(bool(ok ^ noise[i]) if ask else None)
        wrong += int(ask and noise[i])
        hits.append(int(ok))
        buys.append(int(ask))
        trace.extend([*pair, black, white, int(ok), int(ask), int(noise[i])])
        if i%32 == 31:
            board.play(100)
            board.play(100)
            check(board.game_over and len(board.move_history) == 74, 'unfinished game')
            games.append([board.score()['margin_black'], captures])
            history.append(score(p, tasks, exam))
            paid.append(p.paid-before)
    check(not p.pending and sum(buys) == p.paid-before <= cap and len(games) == 4, 'ledger')
    curve = np.mean(history, axis=1)
    reach = next((paid[k] for k, v in enumerate(curve) if v >= .8), None)
    return dict(hits=''.join(map(str, hits)), buys=''.join(map(str, buys)), games=games,
                trajectory=sha256(trace).hexdigest(), history=history, after=paid,
                prior=before, new=sum(buys), total=p.paid, wrong=wrong, declined=declines,
                outcome=sum(hits)/128, start=float(curve[0]), end=float(curve[-1]),
                reached=int(reach is not None), n80=cap+1 if reach is None else reach,
                black=sum(g[0] > 0 for g in games)/4, margin=sum(g[0] for g in games)/4)


def signature(p: Navigator) -> tuple:
    """Full mutable learner state fingerprint for fork isolation."""
    rows = tuple((k, r.wins.tobytes(), r.hint, r.paid, r.seen, r.saved, r.closed,
                  tuple(r.ledger)) for k, r in p.book.items())
    return (p.mode, p.moves, p.paid, p.conflicts, p.pending, tuple(p.delay.rows), rows,
            repr(p.changes), *(tuple(d.items()) for d in
                               (p.address, p.shifts, p.polarity, p.exact, p.learned)))


def probe(p: Navigator, arm: str, test: list, order: list, noise: list, seed: int,
          panel: Exam, revisit: list) -> dict:
    """Preserve all shared evidence in separate copies. Literal only disables composition."""
    check(arm in ARMS, 'fork mode')
    child = deepcopy(p)
    if arm.startswith('literal'):
        child.mode = 'literal'
    before = float(np.mean(score(child, revisit, panel)))
    run = stage(child, test, order, noise, seed+19000, 0, panel, 64 if arm.endswith('64') else 128)
    run['old_start'] = before
    run['old_end'] = float(np.mean(score(child, revisit, panel)))
    run['old_loss'] = max(0., before-run['old_end'])
    return run


def stream(args: tuple) -> tuple:
    seed, domain, original = args
    lang = language()
    panel = Exam(seed)
    p = Navigator(lang.__getitem__, 'shared', phase=seed%1280)
    stages, orders, held = course(seed, domain)
    rng = random.Random(seed*180031)
    receipt = [rng.random() < .06 for _ in range(1280)]
    tests, order, noise = make_tasks(seed, domain)
    result = {}
    for h in range(9):
        if h:
            z = h-1
            start = z*128
            run = stage(p, stages[z], orders[z], receipt[start:start+128], seed, start, panel)
            record = original['stages'][z]
            check(all(record[k] == run[k] for k in ('hits', 'buys')), 'prefix actions')
            check(run['games'] == original['games'][4*z:4*h], 'prefix games')
            check(record['exit'] == run['history'][-1], 'prefix exam')
            check(p.changes == [item for item in original['commits'] if item[0] <= 128*h],
                  'prefix commits')
        check(score(p, held, panel) == original['hold'][h], 'prior exam')
        if h not in HISTORY:
            continue
        base = signature(p)
        result[h] = {key: {arm: probe(p, arm, t, order, noise, seed, panel, stages[0])
                           for arm in ARMS} for key, t in tests.items()}
        check(base == signature(p), 'fork leaked')
    return seed, domain, result


def summarize(rows: list) -> dict:
    n = len(rows)
    weights = np.random.default_rng(18468).multinomial(n, np.full(n, 1./n), size=10000)/n
    keys = ('prior', 'new', 'total', 'wrong', 'declined', 'outcome', 'start', 'end',
            'reached', 'n80', 'old_start', 'old_end', 'old_loss', 'black', 'margin')
    def ci(v):
        return [float(v.mean()), *np.quantile(weights @ v, [.025, .975]).tolist()]
    arms, contrasts, values = {}, {}, {}
    for h in HISTORY:
        for arm in ARMS:
            label = f'{h}_{arm}'
            a = [r[h][arm] for r in rows]
            v = {k: np.array([d[k] for d in a]) for k in keys}
            values[label] = v
            arms[label] = dict(means={k: float(x.mean()) for k, x in v.items()},
                               misses=int(n-v['reached'].sum()), min_paid=int(v['new'].min()),
                               max_paid=int(v['new'].max()), charges=int(v['new'].sum()),
                               games=4*n)
    for h in HISTORY:
        for a, b in ((f'{h}_shared', '0_shared'), (f'{h}_shared', f'{h}_literal'),
                     (f'{h}_shared64', f'{h}_literal64'), (f'{h}_shared64', '0_shared64')):
            contrasts[a+'-'+b] = {k: ci(values[a][k]-values[b][k]) for k in keys}
    return dict(arms=arms, comparisons=contrasts)


def main(workers: int = 2) -> None:
    check(sha256(PLAN.read_bytes()).hexdigest() == LOCK, 'plan')
    original = json.loads(MAIN.read_text())
    domains = ('cyclic', 'irregular')
    out = dict(plan=LOCK, source=sha256(MAIN.read_bytes()).hexdigest(), bootstrap=10000)
    rows = {d: {} for d in domains}
    jobs = [(s, d, original[d][str(s)]['shared']) for d in domains for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s, d, item in pool.map(stream, jobs):
            rows[d][s] = item
            if s%8 == 0:
                print(d, s, flush=True)
    for d in domains:
        out[d] = {key: summarize([{h: item[h][key] for h in HISTORY} for item in rows[d].values()])
                  for key in ('held', 'novel')}
    out['streams'] = rows
    OUT.write_text(json.dumps(out, separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
